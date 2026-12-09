//! F-3 — F16-resident weight representation (dtype-driven, mixed-resident).
//!
//! ADR-0032 §3.1 approves a **Mixed Resident Storage** boundary: the big
//! families (`q`, `k`, `v`, `o`, `gate`, `up`, `down`, `embed`, `embed_t`)
//! stay resident in **F16**, while the small tensors (biases, normalisation
//! weights, `final_norm`) stay resident in **F32**; activations, the KV cache
//! and every accumulator remain F32. ADR-0032 §3.5 makes the selection
//! **dtype-driven**: an F32 payload stores F32 (the id-2 fixtures keep their
//! current behaviour), an F16 payload stores F16.
//!
//! This module is the **representation layer only**:
//!
//! * it stores F16 payloads as raw binary16 bit patterns (`Vec<u16>`) — no
//!   bulk conversion to F32 happens anywhere in this module,
//! * it stores F32 payloads as `Vec<f32>` — today's representation, kept
//!   intact,
//! * it records the dtype, the role, the resident layout (R-1) and the owner
//!   of every weight, so that no tensor is "dtype-ambiguous",
//! * it accounts resident bytes deterministically from element counts and
//!   element widths,
//! * it offers an **opt-in** decode of an F16 payload into a *caller-provided*
//!   F32 buffer (the F-2 primitive), which never materialises a resident F32
//!   copy of a weight.
//!
//! This module performs **no arithmetic**: there is no GEMM, no GEMV, no SIMD
//! and no dispatch here. The kernels that consume an F16 operand are a later
//! unit (the contract's scalar-reference kernel unit and the SIMD units).
//!
//! Ownership and lifetime are structural (plain Rust ownership):
//!
//! * a [`ResidentTensor`] owns its payload outright — one owner, no aliases,
//!   no interior mutability, no `Rc`/`Arc`,
//! * a [`ResidentWeights`] container owns its tensors and is the single owner
//!   of every resident byte it accounts for,
//! * [`ResidentWeights::remove`] transfers ownership out of the container
//!   **without copying** the payload (the buffer pointer is preserved),
//! * dropping the container drops every payload it owns; nothing is kept
//!   alive by a borrow.

#![forbid(unsafe_code)]

use crate::dtype::{DataType, F16};
use crate::f16_convert::f16_to_f32_into;
use std::fmt;

/// The role a weight plays in the model.
///
/// The role decides the resident dtype under the mixed plan
/// (ADR-0032 §3.1): the big families are F16-resident, the small tensors are
/// F32-resident.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WeightRole {
    /// `q`, `k`, `v`, `o`, `gate`, `up`, `down` — the GEMM operand `b`,
    /// pre-transposed `[k, n]` row-major (R-1 successor).
    GemmOperand,
    /// `embed.weight` — row-major `[vocab, hidden]`, used by the token lookup.
    Embed,
    /// `embed_t` — the derived `[hidden, vocab]` transpose that serves the
    /// tied LM head (R-1; deliberately kept resident beside `embed`).
    EmbedT,
    /// Biases, normalisation weights and `final_norm` — F32-resident, so the
    /// RMSNorm and bias-broadcast paths stay untouched.
    Small,
}

impl WeightRole {
    /// Classify a container tensor name.
    ///
    /// The names are the ones the id-2/id-3 containers carry and the ones
    /// listed in ADR-0032 §3.1 and in the implementation contract §3.1:
    ///
    /// ```text
    /// embed.weight                          → Embed
    /// embed_t                               → EmbedT
    /// final_norm.weight                     → Small
    /// layers.<i>.attn.{q,k,v,o}.weight      → GemmOperand
    /// layers.<i>.ffn.{gate,up,down}.weight  → GemmOperand
    /// layers.<i>.attn.{q,k,v}.bias          → Small
    /// layers.<i>.norm.{attn,ffn}.weight     → Small
    /// ```
    ///
    /// `None` means "not a name this container profile defines" — the caller
    /// then decides the role explicitly. The classifier is a convenience; the
    /// role is always carried explicitly by the tensor itself, so no dtype is
    /// ever inferred implicitly at use time.
    pub fn from_tensor_name(name: &str) -> Option<WeightRole> {
        match name {
            "embed.weight" => return Some(WeightRole::Embed),
            "embed_t" => return Some(WeightRole::EmbedT),
            "final_norm.weight" => return Some(WeightRole::Small),
            _ => {}
        }
        let rest = name.strip_prefix("layers.")?;
        let (layer, tail) = rest.split_once('.')?;
        if layer.parse::<u32>().is_err() {
            return None;
        }
        Some(match tail {
            "attn.q.weight" | "attn.k.weight" | "attn.v.weight" | "attn.o.weight"
            | "ffn.gate.weight" | "ffn.up.weight" | "ffn.down.weight" => WeightRole::GemmOperand,
            "attn.q.bias" | "attn.k.bias" | "attn.v.bias" | "norm.attn.weight"
            | "norm.ffn.weight" => WeightRole::Small,
            _ => return None,
        })
    }

    /// Whether this role is resident in F16 under the mixed plan.
    pub const fn is_f16_resident(self) -> bool {
        !matches!(self, WeightRole::Small)
    }
}

/// The resident layout of a weight (the R-1 contract).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ResidentLayout {
    /// Row-major, exactly as stored in the container.
    RowMajor,
    /// Pre-transposed `[k, n]` row-major (R-1) — the layout the GEMM operand
    /// `b` is consumed in. The resident shape is already the transposed one.
    PreTransposed,
}

/// The storage plan of a resident model.
///
/// ADR-0032 §3.5 makes the plan **dtype-driven**: the container's payload
/// dtype selects the plan, never a hard-coded per-architecture table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum StoragePlan {
    /// ADR-0032 §3.1 mixed plan — the big families and `embed`/`embed_t` are
    /// F16-resident, the small tensors stay F32-resident.
    MixedF16,
    /// ADR-0032 §3.5 / F-11 rollback plan — every weight is F32-resident,
    /// exactly as the current build behaves (id-2 fixtures, rollback path).
    AllF32,
}

impl StoragePlan {
    /// The plan selected by a container payload dtype.
    ///
    /// * `F16` payload → [`StoragePlan::MixedF16`],
    /// * `F32` payload → [`StoragePlan::AllF32`] (id-2 fixtures and the
    ///   `weight_storage_f32` rollback path keep their current behaviour),
    /// * any other payload dtype → `None` (this representation serves F16 and
    ///   F32 weights only).
    pub const fn for_payload(payload_dtype: DataType) -> Option<StoragePlan> {
        match payload_dtype {
            DataType::F16 => Some(StoragePlan::MixedF16),
            DataType::F32 => Some(StoragePlan::AllF32),
            _ => None,
        }
    }

    /// The resident dtype this plan assigns to a role.
    pub const fn resident_dtype(self, role: WeightRole) -> DataType {
        match self {
            StoragePlan::MixedF16 => match role {
                WeightRole::Small => DataType::F32,
                _ => DataType::F16,
            },
            StoragePlan::AllF32 => DataType::F32,
        }
    }
}

/// The owner class of a resident weight (implementation contract §3.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WeightOwner {
    /// The payload is the container's own tensor, loaded once and kept for the
    /// whole model session.
    Container,
    /// The payload is a derived tensor (`embed_t`, the R-1 transpose): owned
    /// by the container, built once at load time, never rebuilt per call.
    Derived,
}

/// The owned payload of a resident tensor.
///
/// The dtype is always explicit — the representation never hides the element
/// type behind an ambiguous container.
#[derive(Clone, Debug, PartialEq)]
enum Payload {
    /// Raw binary16 bit patterns (2 bytes per element), little-endian values.
    F16(Vec<u16>),
    /// Binary32 values (4 bytes per element).
    F32(Vec<f32>),
}

impl Payload {
    const fn dtype(&self) -> DataType {
        match self {
            Payload::F16(_) => DataType::F16,
            Payload::F32(_) => DataType::F32,
        }
    }

    fn len(&self) -> usize {
        match self {
            Payload::F16(data) => data.len(),
            Payload::F32(data) => data.len(),
        }
    }
}

/// One resident weight: metadata plus its owned payload.
#[derive(Clone, Debug, PartialEq)]
pub struct ResidentTensor {
    name: String,
    role: WeightRole,
    owner: WeightOwner,
    layout: ResidentLayout,
    shape: Vec<usize>,
    payload: Payload,
}

impl ResidentTensor {
    /// Build an F16-resident weight from raw binary16 bit patterns.
    ///
    /// `data` holds the element values **as stored** (the container order for
    /// [`ResidentLayout::RowMajor`], the R-1 transposed order for
    /// [`ResidentLayout::PreTransposed`]). No conversion to F32 happens here.
    pub fn new_f16(
        name: impl Into<String>,
        role: WeightRole,
        owner: WeightOwner,
        layout: ResidentLayout,
        shape: Vec<usize>,
        data: Vec<u16>,
    ) -> Result<Self, ResidentError> {
        let name = name.into();
        let elements = shape_elements(&name, &shape)?;
        if data.len() != elements {
            return Err(ResidentError::ElementCountMismatch {
                name,
                expected: elements,
                actual: data.len(),
            });
        }
        Ok(Self {
            name,
            role,
            owner,
            layout,
            shape,
            payload: Payload::F16(data),
        })
    }

    /// Build an F32-resident weight — today's representation, unchanged.
    pub fn new_f32(
        name: impl Into<String>,
        role: WeightRole,
        owner: WeightOwner,
        layout: ResidentLayout,
        shape: Vec<usize>,
        data: Vec<f32>,
    ) -> Result<Self, ResidentError> {
        let name = name.into();
        let elements = shape_elements(&name, &shape)?;
        if data.len() != elements {
            return Err(ResidentError::ElementCountMismatch {
                name,
                expected: elements,
                actual: data.len(),
            });
        }
        Ok(Self {
            name,
            role,
            owner,
            layout,
            shape,
            payload: Payload::F32(data),
        })
    }

    /// Build an F32-resident weight by decoding an F16 payload **once, at
    /// construction**.
    ///
    /// This is the rule ADR-0032 §3.1 states for the small tensors: they stay
    /// F32-resident, so an F16 payload is decoded when the weight is built.
    /// The decode uses the F-2 primitive (`f16_to_f32_into`), so the values
    /// are bit-identical to `F16::to_f32` for every one of the 65,536
    /// patterns. It is never applied to a big family — those stay F16.
    pub fn new_f16_as_f32(
        name: impl Into<String>,
        role: WeightRole,
        owner: WeightOwner,
        layout: ResidentLayout,
        shape: Vec<usize>,
        data: Vec<u16>,
    ) -> Result<Self, ResidentError> {
        let name = name.into();
        let elements = shape_elements(&name, &shape)?;
        if data.len() != elements {
            return Err(ResidentError::ElementCountMismatch {
                name,
                expected: elements,
                actual: data.len(),
            });
        }
        let mut decoded = vec![0.0f32; elements];
        f16_to_f32_into(&data, &mut decoded);
        Ok(Self {
            name,
            role,
            owner,
            layout,
            shape,
            payload: Payload::F32(decoded),
        })
    }

    /// The tensor name (the container name).
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The weight role.
    pub fn role(&self) -> WeightRole {
        self.role
    }

    /// The owner class (contract §3.1 ownership table).
    pub fn owner(&self) -> WeightOwner {
        self.owner
    }

    /// The resident layout (R-1).
    pub fn layout(&self) -> ResidentLayout {
        self.layout
    }

    /// The resident shape (already transposed for
    /// [`ResidentLayout::PreTransposed`]).
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The resident element dtype — never ambiguous.
    pub fn dtype(&self) -> DataType {
        self.payload.dtype()
    }

    /// Whether this weight is F16-resident.
    pub fn is_f16(&self) -> bool {
        self.payload.dtype() == DataType::F16
    }

    /// Whether this weight is F32-resident.
    pub fn is_f32(&self) -> bool {
        self.payload.dtype() == DataType::F32
    }

    /// The number of elements.
    pub fn element_count(&self) -> usize {
        self.payload.len()
    }

    /// The resident bytes of this weight (elements × element width).
    pub fn resident_bytes(&self) -> usize {
        self.element_count() * self.dtype().size_of()
    }

    /// The allocated payload bytes of this weight.
    ///
    /// Unlike [`Self::resident_bytes`], this reports the actual `Vec`
    /// capacity and therefore the allocation the owner is retaining.
    pub fn allocated_bytes(&self) -> usize {
        match &self.payload {
            Payload::F16(data) => data.capacity() * std::mem::size_of::<u16>(),
            Payload::F32(data) => data.capacity() * std::mem::size_of::<f32>(),
        }
    }

    /// The raw binary16 bit patterns, when this weight is F16-resident.
    pub fn as_f16(&self) -> Option<&[u16]> {
        match &self.payload {
            Payload::F16(data) => Some(data),
            Payload::F32(_) => None,
        }
    }

    /// The binary32 values, when this weight is F32-resident.
    pub fn as_f32(&self) -> Option<&[f32]> {
        match &self.payload {
            Payload::F32(data) => Some(data),
            Payload::F16(_) => None,
        }
    }

    /// Decode this F16-resident weight into a **caller-provided** F32 buffer.
    ///
    /// This whole-weight decode path never allocates: the destination buffer
    /// belongs to the caller and may be reused across calls (the in-kernel
    /// decode of a later unit works the same way, on a register tile rather
    /// than on a buffer). [`Self::decode_row_into_f32`] is the row-sized
    /// counterpart.
    ///
    /// Errors when the weight is not F16-resident or when the destination
    /// length differs from the element count.
    pub fn decode_into_f32(&self, dst: &mut [f32]) -> Result<(), ResidentError> {
        let data = match &self.payload {
            Payload::F16(data) => data,
            Payload::F32(_) => {
                return Err(ResidentError::NotF16Resident {
                    name: self.name.clone(),
                    dtype: self.payload.dtype(),
                })
            }
        };
        if dst.len() != data.len() {
            return Err(ResidentError::DecodeBufferLength {
                name: self.name.clone(),
                expected: data.len(),
                actual: dst.len(),
            });
        }
        f16_to_f32_into(data, dst);
        Ok(())
    }

    /// Decode a row from this F16-resident weight into an F32 destination.
    ///
    /// The destination must have exactly `width` elements. This is the
    /// row-sized counterpart to [`Self::decode_into_f32`]: it lets callers
    /// gather one embedding row without decoding the complete tensor.
    pub fn decode_row_into_f32(
        &self,
        row: usize,
        width: usize,
        dst: &mut [f32],
    ) -> Result<(), ResidentError> {
        let data = match &self.payload {
            Payload::F16(data) => data,
            Payload::F32(_) => {
                return Err(ResidentError::NotF16Resident {
                    name: self.name.clone(),
                    dtype: self.payload.dtype(),
                })
            }
        };
        if dst.len() != width {
            return Err(ResidentError::DecodeBufferLength {
                name: self.name.clone(),
                expected: width,
                actual: dst.len(),
            });
        }
        let expected_width = self.shape.last().copied().unwrap_or(0);
        if width != expected_width {
            return Err(ResidentError::DecodeRowWidth {
                name: self.name.clone(),
                expected: expected_width,
                actual: width,
            });
        }
        let expected_rows = self.shape.first().copied().unwrap_or(0);
        if row >= expected_rows {
            return Err(ResidentError::DecodeRowOutOfRange {
                name: self.name.clone(),
                row,
                rows: expected_rows,
            });
        }
        let start = row.checked_mul(width).ok_or_else(|| {
            ResidentError::DecodeOffsetOverflow {
                name: self.name.clone(),
            }
        })?;
        let end = start.checked_add(width).ok_or_else(|| {
            ResidentError::DecodeOffsetOverflow {
                name: self.name.clone(),
            }
        })?;
        let source = data.get(start..end).ok_or_else(|| {
            ResidentError::DecodeRowOutOfRange {
                name: self.name.clone(),
                row,
                rows: expected_rows,
            }
        })?;
        f16_to_f32_into(source, dst);
        Ok(())
    }
}

/// The deterministic byte accounting of a resident model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResidentAccounting {
    /// Resident bytes held in F16 payloads.
    pub f16_bytes: usize,
    /// Resident bytes held in F32 payloads.
    pub f32_bytes: usize,
    /// `f16_bytes + f32_bytes`.
    pub total_bytes: usize,
    /// Number of F16-resident tensors.
    pub f16_tensors: usize,
    /// Number of F32-resident tensors.
    pub f32_tensors: usize,
}

impl ResidentAccounting {
    /// The saving against an all-F32 residency of the same tensors.
    pub fn saved_bytes_against_all_f32(&self, elements: usize) -> usize {
        elements.saturating_mul(4).saturating_sub(self.total_bytes)
    }
}

/// One planned resident weight — metadata only, no payload.
///
/// The plan is what the container directory yields before any byte is read;
/// accounting it needs no allocation at all.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidentPlanEntry {
    /// The container tensor name.
    pub name: String,
    /// The weight role.
    pub role: WeightRole,
    /// The resident shape (post R-1 transpose where applicable).
    pub shape: Vec<usize>,
}

impl ResidentPlanEntry {
    /// Build a plan entry from a container name and a resident shape.
    pub fn new(name: impl Into<String>, role: WeightRole, shape: Vec<usize>) -> Self {
        Self {
            name: name.into(),
            role,
            shape,
        }
    }

    /// The number of elements this entry accounts for.
    pub fn element_count(&self) -> Result<usize, ResidentError> {
        shape_elements(&self.name, &self.shape)
    }
}

/// Account a plan without materialising any payload.
///
/// This is the deterministic accounting path (implementation contract §7.2):
/// the sum of `elements × element width` over the planned tensors. It is how
/// the resident target of ADR-0032 §3.6 is computed from the container
/// directory, with no weight bytes read at all.
pub fn plan_resident_bytes(
    plan: StoragePlan,
    entries: &[ResidentPlanEntry],
) -> Result<ResidentAccounting, ResidentError> {
    let mut accounting = ResidentAccounting::default();
    for entry in entries {
        let elements = entry.element_count()?;
        let dtype = plan.resident_dtype(entry.role);
        let bytes = elements
            .checked_mul(dtype.size_of())
            .ok_or_else(|| ResidentError::ByteOverflow {
                name: entry.name.clone(),
            })?;
        accounting.total_bytes = accounting
            .total_bytes
            .checked_add(bytes)
            .ok_or_else(|| ResidentError::ByteOverflow {
                name: entry.name.clone(),
            })?;
        match dtype {
            DataType::F16 => {
                accounting.f16_bytes += bytes;
                accounting.f16_tensors += 1;
            }
            _ => {
                accounting.f32_bytes += bytes;
                accounting.f32_tensors += 1;
            }
        }
    }
    Ok(accounting)
}

/// The owner of every resident byte: a model-level container of resident
/// weights.
///
/// The container owns its tensors outright and is the single owner of the
/// bytes it accounts for. Insertion is transactional: a rejected tensor
/// leaves the container exactly as it was.
#[derive(Clone, Debug, PartialEq)]
pub struct ResidentWeights {
    architecture_id: u32,
    plan: StoragePlan,
    tensors: Vec<ResidentTensor>,
}

impl ResidentWeights {
    /// An empty container for `architecture_id` under `plan`.
    pub fn new(architecture_id: u32, plan: StoragePlan) -> Self {
        Self {
            architecture_id,
            plan,
            tensors: Vec::new(),
        }
    }

    /// The architecture id the container serves (2 or 3 in this project).
    pub fn architecture_id(&self) -> u32 {
        self.architecture_id
    }

    /// The storage plan in force.
    pub fn plan(&self) -> StoragePlan {
        self.plan
    }

    /// Insert a tensor.
    ///
    /// The tensor's dtype must equal the plan's dtype for its role — this is
    /// the check that keeps the representation unambiguous (a big family may
    /// not silently sit in F32, and a small tensor may not silently sit in
    /// F16). A duplicate name is refused; the container is left untouched on
    /// any error.
    pub fn insert(&mut self, tensor: ResidentTensor) -> Result<(), ResidentError> {
        if self.contains(tensor.name()) {
            return Err(ResidentError::DuplicateName(tensor.name().to_string()));
        }
        let expected = self.plan.resident_dtype(tensor.role());
        if tensor.dtype() != expected {
            return Err(ResidentError::DtypeMismatch {
                name: tensor.name().to_string(),
                expected,
                actual: tensor.dtype(),
            });
        }
        self.tensors.push(tensor);
        Ok(())
    }

    /// Whether a tensor with this name is resident.
    pub fn contains(&self, name: &str) -> bool {
        self.tensors.iter().any(|t| t.name() == name)
    }

    /// Borrow a resident tensor.
    pub fn get(&self, name: &str) -> Option<&ResidentTensor> {
        self.tensors.iter().find(|t| t.name() == name)
    }

    /// Decode one row from the named F16-resident weight into an F32 destination.
    pub fn decode_named_row_into_f32(
        &self,
        name: &str,
        row: usize,
        width: usize,
        dst: &mut [f32],
    ) -> Result<(), ResidentError> {
        self.get(name)
            .ok_or_else(|| ResidentError::MissingTensor(name.to_string()))?
            .decode_row_into_f32(row, width, dst)
    }

    /// Mutably borrow a resident tensor (the dtype and the shape stay fixed).
    pub fn get_mut(&mut self, name: &str) -> Option<&mut ResidentTensor> {
        self.tensors.iter_mut().find(|t| t.name() == name)
    }

    /// Move a resident tensor **out** of the container.
    ///
    /// Ownership transfer without copying: the payload buffer is the very
    /// same allocation, and the container's accounting drops by that
    /// tensor's bytes.
    pub fn remove(&mut self, name: &str) -> Option<ResidentTensor> {
        let index = self.tensors.iter().position(|t| t.name() == name)?;
        Some(self.tensors.remove(index))
    }

    /// The number of resident tensors.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Whether the container holds no tensor.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Iterate over the resident tensors in insertion order.
    pub fn iter(&self) -> std::slice::Iter<'_, ResidentTensor> {
        self.tensors.iter()
    }

    /// The resident bytes held in F16 payloads.
    pub fn f16_bytes(&self) -> usize {
        self.tensors
            .iter()
            .filter(|t| t.is_f16())
            .map(|t| t.resident_bytes())
            .sum()
    }

    /// The resident bytes held in F32 payloads.
    pub fn f32_bytes(&self) -> usize {
        self.tensors
            .iter()
            .filter(|t| t.is_f32())
            .map(|t| t.resident_bytes())
            .sum()
    }

    /// The total resident bytes.
    pub fn total_resident_bytes(&self) -> usize {
        self.f16_bytes() + self.f32_bytes()
    }

    /// The resident bytes of one role.
    pub fn bytes_for_role(&self, role: WeightRole) -> usize {
        self.tensors
            .iter()
            .filter(|t| t.role() == role)
            .map(|t| t.resident_bytes())
            .sum()
    }

    /// The number of elements resident across all tensors.
    pub fn total_elements(&self) -> usize {
        self.tensors.iter().map(|t| t.element_count()).sum()
    }

    /// The allocated payload bytes held in F16 tensors.
    pub fn f16_allocated_bytes(&self) -> usize {
        self.tensors
            .iter()
            .filter(|t| t.is_f16())
            .map(|t| t.allocated_bytes())
            .sum()
    }

    /// The allocated payload bytes held in F32 tensors.
    pub fn f32_allocated_bytes(&self) -> usize {
        self.tensors
            .iter()
            .filter(|t| t.is_f32())
            .map(|t| t.allocated_bytes())
            .sum()
    }

    /// The total allocated payload bytes.
    pub fn total_allocated_bytes(&self) -> usize {
        self.f16_allocated_bytes() + self.f32_allocated_bytes()
    }

    /// Duplicate resident bytes — always `0` by construction.
    ///
    /// Every tensor is owned once, under a unique name (duplicates are
    /// refused at insertion), so no weight is resident twice. The scan is
    /// kept as a defensive stat for the later accounting gate.
    pub fn duplicate_resident_bytes(&self) -> usize {
        let mut seen: Vec<&str> = Vec::with_capacity(self.tensors.len());
        let mut duplicate = 0usize;
        for tensor in &self.tensors {
            if seen.contains(&tensor.name()) {
                duplicate += tensor.resident_bytes();
            } else {
                seen.push(tensor.name());
            }
        }
        duplicate
    }

    /// Temporary bytes held by the container — always `0`.
    ///
    /// The container owns resident payloads only. Decoding happens into
    /// caller-provided buffers, so the representation keeps no scratch of its
    /// own and never builds a second, full-F32 copy of the model.
    pub fn temporary_bytes(&self) -> usize {
        0
    }

    /// The allocated-byte accounting of this container.
    pub fn allocated_accounting(&self) -> ResidentAccounting {
        let mut accounting = ResidentAccounting::default();
        for tensor in &self.tensors {
            let bytes = tensor.allocated_bytes();
            accounting.total_bytes += bytes;
            if tensor.is_f16() {
                accounting.f16_bytes += bytes;
                accounting.f16_tensors += 1;
            } else {
                accounting.f32_bytes += bytes;
                accounting.f32_tensors += 1;
            }
        }
        accounting
    }

    /// The deterministic accounting of this container.
    pub fn accounting(&self) -> ResidentAccounting {
        let mut accounting = ResidentAccounting::default();
        for tensor in &self.tensors {
            let bytes = tensor.resident_bytes();
            accounting.total_bytes += bytes;
            if tensor.is_f16() {
                accounting.f16_bytes += bytes;
                accounting.f16_tensors += 1;
            } else {
                accounting.f32_bytes += bytes;
                accounting.f32_tensors += 1;
            }
        }
        accounting
    }
}

fn shape_elements(name: &str, shape: &[usize]) -> Result<usize, ResidentError> {
    if shape.is_empty() {
        return Err(ResidentError::EmptyShape(name.to_string()));
    }
    let mut elements = 1usize;
    for &dim in shape {
        if dim == 0 {
            return Err(ResidentError::ZeroDimension(name.to_string()));
        }
        elements = elements
            .checked_mul(dim)
            .ok_or_else(|| ResidentError::ShapeOverflow(name.to_string()))?;
    }
    Ok(elements)
}

/// Everything that can go wrong while building a resident representation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResidentError {
    /// The shape carries no dimension.
    EmptyShape(String),
    /// The shape carries a zero-sized dimension.
    ZeroDimension(String),
    /// The shape volume overflows `usize`.
    ShapeOverflow(String),
    /// The payload length differs from the shape volume.
    ElementCountMismatch {
        /// The tensor name.
        name: String,
        /// The expected element count.
        expected: usize,
        /// The actual payload length.
        actual: usize,
    },
    /// Two tensors would share a name.
    DuplicateName(String),
    /// The tensor's dtype does not match the plan for its role.
    DtypeMismatch {
        /// The tensor name.
        name: String,
        /// The dtype the plan requires.
        expected: DataType,
        /// The dtype the tensor carries.
        actual: DataType,
    },
    /// A decode was requested for a weight that is not F16-resident.
    NotF16Resident {
        /// The tensor name.
        name: String,
        /// The dtype the tensor carries.
        dtype: DataType,
    },
    /// The decode destination length differs from the expected element count.
    DecodeBufferLength {
        /// The tensor name.
        name: String,
        /// The expected buffer length.
        expected: usize,
        /// The actual buffer length.
        actual: usize,
    },
    /// A row decode used a width different from the tensor's row width.
    DecodeRowWidth {
        /// The tensor name.
        name: String,
        /// The width declared by the resident shape.
        expected: usize,
        /// The width requested by the caller.
        actual: usize,
    },
    /// A row decode addressed a row outside the resident tensor.
    DecodeRowOutOfRange {
        /// The tensor name.
        name: String,
        /// The requested row index.
        row: usize,
        /// The number of resident rows.
        rows: usize,
    },
    /// A row offset or end computation overflowed `usize`.
    DecodeOffsetOverflow {
        /// The tensor name.
        name: String,
    },
    /// A named tensor is absent from the resident container.
    MissingTensor(String),
    /// The byte accounting overflowed `usize`.
    ByteOverflow {
        /// The tensor name.
        name: String,
    },
}

impl fmt::Display for ResidentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ResidentError::EmptyShape(name) => {
                write!(f, "resident tensor {name:?} carries an empty shape")
            }
            ResidentError::ZeroDimension(name) => {
                write!(f, "resident tensor {name:?} carries a zero-sized dimension")
            }
            ResidentError::ShapeOverflow(name) => {
                write!(f, "resident tensor {name:?} shape volume overflows usize")
            }
            ResidentError::ElementCountMismatch {
                name,
                expected,
                actual,
            } => write!(
                f,
                "resident tensor {name:?} carries {actual} elements but its shape declares {expected}"
            ),
            ResidentError::DuplicateName(name) => {
                write!(f, "resident tensor {name:?} is already resident in this container")
            }
            ResidentError::DtypeMismatch {
                name,
                expected,
                actual,
            } => write!(
                f,
                "resident tensor {name:?} carries dtype {} but the storage plan requires {}",
                actual.as_str(),
                expected.as_str()
            ),
            ResidentError::NotF16Resident { name, dtype } => write!(
                f,
                "resident tensor {name:?} is {} — only an f16-resident weight can be decoded",
                dtype.as_str()
            ),
            ResidentError::DecodeBufferLength {
                name,
                expected,
                actual,
            } => write!(
                f,
                "decode destination for {name:?} holds {actual} elements but the weight declares {expected}"
            ),
            ResidentError::DecodeRowWidth {
                name,
                expected,
                actual,
            } => write!(
                f,
                "row decode for {name:?} requested width {actual} but the resident row width is {expected}"
            ),
            ResidentError::DecodeRowOutOfRange { name, row, rows } => write!(
                f,
                "row decode for {name:?} requested row {row} but the resident tensor has {rows} rows"
            ),
            ResidentError::DecodeOffsetOverflow { name } => write!(
                f,
                "row decode for {name:?} overflowed its byte or element offset"
            ),
            ResidentError::MissingTensor(name) => {
                write!(f, "resident tensor {name:?} is absent from this container")
            }
            ResidentError::ByteOverflow { name } => {
                write!(f, "resident byte accounting overflowed usize at {name:?}")
            }
        }
    }
}

impl std::error::Error for ResidentError {}

/// Decode an F16 payload with the F-2 primitive — exposed for the engine's
/// later load path (F-4/F-5) so that the decode logic exists in exactly one
/// place.
pub fn decode_f16_payload(data: &[u16], dst: &mut [f32]) {
    f16_to_f32_into(data, dst);
}

/// The F16 payload of a tensor, as bit patterns — a convenience for the
/// engine's later load path.
pub fn f16_bits(bits: u16) -> F16 {
    F16(bits.to_le_bytes())
}
