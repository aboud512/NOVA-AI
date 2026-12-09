//! The IR module model.
//!
//! A [`Module`] is a typed, self-describing description of a computation.
//! It carries its own metadata, the complete six-part schema-version block,
//! a closed type table, constants, functions, resources, external artefact
//! references, the capability manifest and — optionally, and never used by
//! the validator — a debug section.
//!
//! # What the model holds, and what it does not
//!
//! * The model holds **only** what the spec §3 puts in a module, plus a
//!   few inspection helpers. It holds no binary form, no offsets, no
//!   addresses, no execution state and no engine handles.
//! * Type ids are **positions in the type table** (`Vec<IrType>` index);
//!   the ids referenced from constants, ops, functions and resources must
//!   therefore all be `< types.len()` — that is what "type ids are dense
//!   from zero" means in memory.
//! * The module is validated by [`crate::validate`]; this file contains no
//!   rules.

use std::collections::BTreeSet;

use nova_types::{Effect, Tier};

use crate::regions::RegionKind;
use crate::types::IrType;
use crate::value::ResourceKind;

/// The schema version implemented by this crate.
pub const SCHEMA_VERSION: &str = "1.0";
/// The effect set version.
pub const EFFECT_SET_VERSION: &str = "1.0";
/// The resource descriptor version.
pub const RESOURCE_DESCRIPTOR_VERSION: &str = "1.0";
/// The IR schema identifier of the inspection document (`nova-agent-interface`).
pub const IR_SCHEMA_ID: &str = "nova.ir/1";
/// The capability catalogue schema identifier, bound by every module.
pub const CAPABILITIES_SCHEMA_ID: &str = "nova.capabilities/1";

/// The `META` section of a module.
///
/// `request_id`, when present, is the id of the request that produced the
/// module — the human-auditable link between the two contracts
/// (`STRUCTURED_REQUEST_SCHEMA.md` §8). It is absent for hand-written
/// test modules.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ModuleMeta {
    /// The module's name.
    pub name: String,
    /// The producer of the module (e.g. `"nova-compiler"`).
    pub producer: String,
    /// The producing toolchain's version.
    pub toolchain_version: String,
    /// The originating request id, when the module was produced from one.
    pub request_id: Option<String>,
    /// The IR schema version this module was produced against.
    pub ir_schema_version: String,
}

/// The six mandatory schema versions (`spec/ir/nir-format.md` §6.2).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SchemaVersions {
    /// `ir_schema_version`.
    pub ir_schema_version: String,
    /// `request_schema_version`.
    pub request_schema_version: String,
    /// `type_system_version`.
    pub type_system_version: String,
    /// `effect_set_version`.
    pub effect_set_version: String,
    /// `resource_descriptor_version`.
    pub resource_descriptor_version: String,
    /// `codegen_abi_version`.
    pub codegen_abi_version: String,
}

impl SchemaVersions {
    /// The defaults this crate implements.
    pub fn published() -> SchemaVersions {
        SchemaVersions {
            ir_schema_version: SCHEMA_VERSION.to_owned(),
            request_schema_version: "1.0".to_owned(),
            type_system_version: "1.0".to_owned(),
            effect_set_version: EFFECT_SET_VERSION.to_owned(),
            resource_descriptor_version: RESOURCE_DESCRIPTOR_VERSION.to_owned(),
            codegen_abi_version: "0".to_owned(),
        }
    }
}

/// A constant entry (`CONSTS`).
///
/// `bytes` carries the constant's payload exactly as the container would;
/// this model does not encode or decode it — the payload is opaque bytes
/// here, like any file bytes would be to the format layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConstantDecl {
    /// The constant's ordinal id, dense from zero.
    pub const_id: u32,
    /// The id of the constant's type in the type table.
    pub type_id: u32,
    /// The payload bytes of the constant.
    pub bytes: Vec<u8>,
}

/// The budget a region carries (`budget_charge`).
///
/// `None` in a field means *not declared*; the validator rejects an
/// undeclared `mem_bytes` for every region kind that must declare one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BudgetCharge {
    /// The declared memory charge, in bytes.
    pub mem_bytes: Option<u64>,
    /// The declared operation charge.
    pub ops: Option<u64>,
    /// The declared thread charge.
    pub threads: Option<u32>,
    /// The declared wall-clock charge, in milliseconds.
    pub wall_ms: Option<u64>,
}

impl BudgetCharge {
    /// A budget charge with everything declared (the ordinary case).
    pub fn declared(mem_bytes: u64, ops: u64, threads: u32, wall_ms: u64) -> BudgetCharge {
        BudgetCharge {
            mem_bytes: Some(mem_bytes),
            ops: Some(ops),
            threads: Some(threads),
            wall_ms: Some(wall_ms),
        }
    }

    /// A charge whose `mem_bytes` is declared (the other three zero).
    pub fn memory(mem_bytes: u64) -> BudgetCharge {
        BudgetCharge {
            mem_bytes: Some(mem_bytes),
            ops: Some(0),
            threads: Some(0),
            wall_ms: Some(0),
        }
    }
}

/// One operation invocation inside a region.
///
/// The `op_id` names an operation from the published catalogue
/// (`crate::ops::OPERATIONS`); `operands` and `results` are type ids.
/// Attributes are deliberately absent — this model validates the
/// *structure* of a module, and no attribute is meaningful yet.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpInstance {
    /// The operation id, exactly as published.
    pub op_id: String,
    /// The operand type ids, in order.
    pub operands: Vec<u32>,
    /// The result type ids, in order.
    pub results: Vec<u32>,
}

/// A region (`FUNCS` bodies are region trees).
///
/// `bound` carries `steps` for `train_loop`, the static bound for
/// `control_region`, and is absent otherwise. `contents` is a
/// placeholder that exists only so the validator can reject a data source
/// that carries file contents (spec: a data source is a specification,
/// never its contents).
#[derive(Debug, Clone, PartialEq)]
pub struct Region {
    /// The kind of the region.
    pub kind: RegionKind,
    /// The bound (`steps` for `train_loop`, the loop bound for
    /// `control_region`).
    pub bound: Option<u64>,
    /// The budget the region carries.
    pub budget: BudgetCharge,
    /// The operations, in order.
    pub ops: Vec<OpInstance>,
    /// Nested regions.
    pub regions: Vec<Region>,
    /// For a `data_source`, the contents it must never carry. `Some`
    /// means *rejected by the validator*.
    pub contents: Option<Vec<u8>>,
}

/// A function entry (`FUNCS`).
#[derive(Debug, Clone, PartialEq)]
pub struct Function {
    /// The function's ordinal id, dense from zero.
    pub func_id: u32,
    /// The function's name. The entry function is exactly `"entry"`.
    pub name: String,
    /// The parameter type ids.
    pub params: Vec<u32>,
    /// The result type ids.
    pub results: Vec<u32>,
    /// The effects the function declares, sorted.
    pub effects: BTreeSet<Effect>,
    /// The function's top-level regions.
    pub regions: Vec<Region>,
}

/// A declared resource (`RESOURCES`).
///
/// Hardware is declared per resource: a resource that supports a certain
/// SIMD tier carries `hardware: Some(tier)`. The module-level requirement
/// lives in [`Capabilities::hardware_min_tier`]; the pair is the
/// arrangement the static validator checks for capability satisfiability.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceDecl {
    /// The resource's name, unique in the module.
    pub id: String,
    /// The resource's kind.
    pub kind: ResourceKind,
    /// Who owns it.
    pub ownership: Ownership,
    /// Its lifetime scope.
    pub lifetime: Lifetime,
    /// The declared memory footprint, in bytes.
    pub mem_bytes: u64,
    /// For `kind == Seed`, the seed value; `None` otherwise.
    pub seed: Option<u64>,
    /// The highest SIMD tier this resource supports, when it declares one.
    pub hardware: Option<Tier>,
    /// Whether the resource is reusable across iterations.
    pub reuse: bool,
}

/// Who owns a resource.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Ownership {
    /// Owned by the module; released with it.
    Owned,
    /// Borrowed; ownership lives elsewhere.
    Borrowed,
}

impl Ownership {
    /// The kind's name as it appears in a document.
    pub const fn as_str(self) -> &'static str {
        match self {
            Ownership::Owned => "owned",
            Ownership::Borrowed => "borrowed",
        }
    }
}

/// The scope in which a resource lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Lifetime {
    /// The whole module.
    Module,
    /// The session.
    Session,
    /// A training loop.
    TrainLoop,
}

impl Lifetime {
    /// The scope's name as it appears in a document.
    pub const fn as_str(self) -> &'static str {
        match self {
            Lifetime::Module => "module",
            Lifetime::Session => "session",
            Lifetime::TrainLoop => "train_loop",
        }
    }
}

/// An external artefact reference (`EXTERNS`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternRef {
    /// The artefact's identifier (`m://models/…`).
    pub artefact_id: String,
    /// The kind of artefact.
    pub kind: ExternKind,
    /// The digest algorithm (`sha256` only, in this version).
    pub hash_alg: String,
    /// The digest, non-empty.
    pub hash: String,
    /// The explicit version, non-empty.
    pub version: String,
    /// The declared size, in bytes.
    pub size_bytes: u64,
    /// A resolution hint; never trusted for integrity.
    pub uri_hint: Option<String>,
}

/// The kind of an external artefact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ExternKind {
    /// Model weights.
    Model,
    /// A tokenizer.
    Tokenizer,
    /// A dataset.
    Dataset,
    /// Optimizer state.
    Optimizer,
}

impl ExternKind {
    /// The kind's name as it appears in a document.
    pub const fn as_str(self) -> &'static str {
        match self {
            ExternKind::Model => "model",
            ExternKind::Tokenizer => "tokenizer",
            ExternKind::Dataset => "dataset",
            ExternKind::Optimizer => "optimizer",
        }
    }
}

/// The capability manifest (`CAPABILITIES`).
///
/// Binds the module to `nova.capabilities/1` and declares everything the
/// host must know before the module may be executed: the effects the
/// module may perform, the hardware it requires, and the total budget it
/// may charge. The validator checks these against the functions, ops and
/// resources of the module — never against a session, which does not
/// exist inside the IR.
#[derive(Debug, Clone, PartialEq)]
pub struct Capabilities {
    /// The effects the module performs — a superset of every function's
    /// declared effects (spec §3, §7).
    pub effects: BTreeSet<Effect>,
    /// The minimum execution tier the module requires.
    pub hardware_min_tier: Tier,
    /// The total budget the module may charge, in bytes.
    pub budget_mem_bytes: u64,
    /// The schema the manifest binds to.
    pub binds_to: String,
}

/// A provenance record for one operation (`DEBUG`).
///
/// Links an operation to the part of the request that produced it
/// (`COMPILER_SPEC.md` §4.3, ADR-0024). Provenance is **advisory and
/// never semantic**: it is optional everywhere, is excluded from the
/// canonical byte comparison (`spec/ir/nir-format.md` §9 rule 6) and from
/// validation, does not take part in the execution semantics of any op,
/// and may not change any diagnostic code. It is exempted from the
/// container's *integrity* checksums only in the sense that the DEBUG
/// section itself is carried there — the DEBUG payload is integrity-
/// checked like any other section; see `DOCUMENT_MANIFEST.md` §10.4 and
/// `STATE.md` `O-phase2-04` for the adopted reading.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct OpProvenance {
    /// The function the op belongs to.
    pub func_id: u32,
    /// The op's zero-based index within the function's op traversal
    /// (regions pre-order: each region's own ops first, in list order,
    /// then nested regions in order — counted once at definition time,
    /// never per loop iteration).
    pub op_index: u32,
    /// The request id of the request that produced the module.
    pub request_id: String,
    /// The request path the op originated from (e.g.
    /// `tensor_graph.ops[3]`), or `derived:<pass-id>` for a pass-rewritten
    /// op.
    pub request_path: String,
    /// The request intent the op originated from (the published intents,
    /// e.g. `execute`, `inspect`).
    pub intent: String,
}

/// Optional debug annotations (`DEBUG`).
///
/// Never read by the validator; present so the field is representable.
/// Carries human notes and the optional provenance records; both are
/// excluded from the canonical byte comparison and never affect meaning.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DebugInfo {
    /// Free-form human notes.
    pub notes: Vec<String>,
    /// The provenance records, in producer order; matching is by
    /// `(func_id, op_index)`.
    pub provenance: Vec<OpProvenance>,
}

/// A whole NOVA IR module (`spec/ir/nir-format.md` §7 self-description).
#[derive(Debug, Clone, PartialEq)]
pub struct Module {
    /// The `META` block.
    pub meta: ModuleMeta,
    /// The six mandatory schema versions.
    pub schema_versions: SchemaVersions,
    /// The closed type table; type id is the index.
    pub types: Vec<IrType>,
    /// The constants; `const_id` is the index.
    pub consts: Vec<ConstantDecl>,
    /// The functions; `func_id` is the index within this vector.
    pub functions: Vec<Function>,
    /// The declared resources.
    pub resources: Vec<ResourceDecl>,
    /// The external artefact references.
    pub externs: Vec<ExternRef>,
    /// The capability manifest.
    pub capabilities: Capabilities,
    /// The optional debug block.
    pub debug: Option<DebugInfo>,
}

impl Module {
    /// An empty module with published defaults — for tests and builders.
    pub fn new() -> Module {
        Module {
            meta: ModuleMeta::default(),
            schema_versions: SchemaVersions::published(),
            types: Vec::new(),
            consts: Vec::new(),
            functions: Vec::new(),
            resources: Vec::new(),
            externs: Vec::new(),
            capabilities: Capabilities {
                effects: BTreeSet::new(),
                hardware_min_tier: Tier::Scalar,
                budget_mem_bytes: 0,
                binds_to: CAPABILITIES_SCHEMA_ID.to_owned(),
            },
            debug: None,
        }
    }
}

impl Default for Module {
    fn default() -> Module {
        Module::new()
    }
}
