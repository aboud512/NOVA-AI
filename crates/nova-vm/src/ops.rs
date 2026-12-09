//! The semantics of the IR operations the reference interpreter implements.
//!
//! Only the operations listed in `STATE.md` for unit P-W4 are implemented;
//! every other operation — including the ones the validator accepts, such
//! as `matmul.gemm` — is rejected with `NOVA5010`. The whole file is
//! deterministic: no clocks, no random sources outside the seeded stream,
//! no iteration over an unordered container.
//!
//! # The encoding this crate expects for constants
//!
//! Constants are matched to `const.*` ops by **type id** (the only wiring
//! the model carries): an op uses the first unused constant whose
//! `type_id` equals the op's result type id. Payload layouts:
//!
//! * `const.scalar` — little-endian fixed width (`i8`/`u8`/`bool`: 1
//!   byte, `i16`/`u16`: 2, `i32`/`u32`/`f32`: 4, `i64`/`u64`/`f64`: 8);
//! * `const.shape` — a sequence of `u64` little-endian extents;
//! * `const.tensor` — `element_count` elements back-to-back: `f32`/`i32`
//!   as 4-byte little-endian (`i32` lanes exact only up to 2²⁴),
//!   `i8`/`u8` as one byte each.
//!
//! # The shape conventions (no attributes exist in the model)
//!
//! * `shape.reshape` — the result shape is read from the op's declared
//!   result type; the element count must match; row-major order is
//!   preserved.
//! * `shape.slice` — the **leading box** of the declared result shape,
//!   from the origin. The model carries no offsets, strides or kinds; a
//!   leading box is the only slice the module can express.
//! * `shape.transpose` — the axes are reversed.
//! * `shape.expand` — the result shape comes from the declared result
//!   type; size-1 dimensions (or missing leading dimensions) expand.
//! * `shape.concat` — the axis is inferred as the first axis where the
//!   two inputs differ; both inputs' ranks must match; the differing
//!   dimension must equal the declared result dimension.
//!
//! # Lanes and rounding
//!
//! Float lanes compute in `f32` (IEEE rounding at every operation).
//! Integer lanes compute in `i64`, are range-checked to the declared
//! element (`i8`/`u8`/`i32`) on store (`NOVA2002` on overflow, never
//! wrapped), and hold exact values only up to 2²⁴. `cast.to_i32`
//! truncates toward zero. Non-finite float results trap (`NOVA7011`).
//! Reductions use a fixed binary tree over the flat index, independent of
//! any thread count; `arg*` scan sequentially and the first index wins
//! ties. Activations and `act.softmax` compute on `f32` lanes only;
//! `softmax` subtracts the tree-max before the exponentials.

use std::f32::consts::PI;

use nova_errors::Diagnostic;
use nova_ir::module::OpInstance;
use nova_ir::types::{Element, IrType, Scalar};
use nova_tensor::{dispatch_arith, dispatch_reduce, ArithOp, Policy, ReduceOp};

use crate::exec::{concrete_dims, resolve_arena, Buffer, ScalarValue, State, Tensor, Value, MAX_BUFFER_BYTES};

fn diag(code: &str, path: impl Into<String>, message: impl Into<String>) -> Diagnostic {
    Diagnostic::new(code, message).with_path(path.into())
}

fn tensor(value: Value, op_id: &str, slot: usize) -> Result<Tensor, Diagnostic> {
    match value {
        Value::Tensor(t) => Ok(t),
        other => Err(diag(
            "NOVA2104",
            format!("op[{op_id}].operand{slot}"),
            format!("the operand is a `{}`; `{op_id}` requires a tensor", other.kind()),
        )),
    }
}

fn scalar(value: Value, op_id: &str, slot: usize) -> Result<ScalarValue, Diagnostic> {
    match value {
        Value::Scalar(s) => Ok(s),
        other => Err(diag(
            "NOVA2104",
            format!("op[{op_id}].operand{slot}"),
            format!("the operand is a `{}`; `{op_id}` requires a scalar", other.kind()),
        )),
    }
}

fn buffer(value: Value, op_id: &str, slot: usize) -> Result<Buffer, Diagnostic> {
    match value {
        Value::Buffer(b) => Ok(b),
        other => Err(diag(
            "NOVA2104",
            format!("op[{op_id}].operand{slot}"),
            format!("the operand is a `{}`; `{op_id}` requires a buffer", other.kind()),
        )),
    }
}

/// The lane family of an element; rejects the storage-only and `f64`
/// elements, which are outside the reference's scope.
enum Lane {
    Float,
    Int,
}

fn lane(element: &Element, op_id: &str) -> Result<Lane, Diagnostic> {
    match element {
        Element::F32 => Ok(Lane::Float),
        Element::I8 | Element::U8 | Element::I32 => Ok(Lane::Int),
        _ => Err(diag(
            "NOVA2006",
            format!("op[{op_id}]"),
            format!("the reference interpreter computes on f32 and i8/u8/i32 lanes; `{}` storage is out of scope", element.as_str()),
        )),
    }
}

fn as_i64(value: f32) -> i64 {
    value as i64
}

/// The i64 lane, range-checked to the declared element.
fn int_store(element: &Element, value: i64) -> Result<f32, Diagnostic> {
    let (min, max) = match element {
        Element::I8 => (-128i64, 127i64),
        Element::U8 => (0, 255),
        Element::I32 => (i32::MIN as i64, i32::MAX as i64),
        _ => (i64::MIN, i64::MAX),
    };
    if value < min || value > max {
        return Err(diag(
            "NOVA2002",
            "int",
            format!("the integer value {value} is out of range for `{}`; overflow is rejected, never wrapped", element.as_str()),
        ));
    }
    Ok(value as f32)
}

fn finish_float(op_id: &str, value: f32) -> Result<f32, Diagnostic> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(diag(
            "NOVA7011",
            format!("op[{op_id}]"),
            format!("the operation `{op_id}` produced a non-finite result (NaN or infinity)"),
        ))
    }
}

fn checked_count(dims: &[u64], op_id: &str) -> Result<usize, Diagnostic> {
    let count = Tensor::checked_count(dims)?;
    usize::try_from(count).map_err(|_| {
        diag("NOVA2002", format!("op[{op_id}]"), "the element count does not fit a usize on this platform")
    })
}

fn strides(dims: &[u64]) -> Vec<u64> {
    let mut result = vec![1u64; dims.len()];
    for axis in (0..dims.len().saturating_sub(1)).rev() {
        result[axis] = result[axis + 1].saturating_mul(dims[axis + 1]);
    }
    result
}

fn broadcast_dims(a: &[u64], b: &[u64]) -> Result<Vec<u64>, Diagnostic> {
    let rank = a.len().max(b.len());
    let mut out = vec![1u64; rank];
    for index in (0..rank).rev() {
        let offset = rank - 1 - index;
        let ad = if index + 1 > a.len() { 1 } else { a[a.len() - 1 - offset] };
        let bd = if index + 1 > b.len() { 1 } else { b[b.len() - 1 - offset] };
        out[index] = if ad == bd {
            ad
        } else if ad == 1 {
            bd
        } else if bd == 1 {
            ad
        } else {
            return Err(diag(
                "NOVA2007",
                "broadcast",
                format!("the dimensions {ad} and {bd} cannot be broadcast together"),
            ));
        };
    }
    Ok(out)
}

/// Broadcasts tensors and returns the common dims plus, per input, the
/// input-linear index of every output element (row-major).
fn broadcast_map(inputs: &[&Tensor]) -> Result<(Vec<u64>, usize, Vec<Vec<u64>>), Diagnostic> {
    let mut out_dims: Vec<u64> = Vec::new();
    for input in inputs {
        out_dims = if out_dims.is_empty() {
            input.dims.clone()
        } else {
            broadcast_dims(&out_dims, &input.dims)?
        };
    }
    let count = checked_count(&out_dims, "broadcast")?;
    let out_strides = strides(&out_dims);
    let mut maps = Vec::with_capacity(inputs.len());
    for input in inputs {
        let input_strides = strides(&input.dims);
        let rank_gap = out_dims.len().saturating_sub(input.dims.len());
        let mut map = Vec::with_capacity(count);
        for out_index in 0..(count as u64) {
            let mut offset = 0u64;
            for axis in 0..out_dims.len() {
                let coord = (out_index / out_strides[axis]) % out_dims[axis];
                let input_axis = axis as i64 - rank_gap as i64;
                if input_axis >= 0 {
                    let input_axis = input_axis as usize;
                    if input.dims[input_axis] != 1 {
                        offset = offset.saturating_add(coord.saturating_mul(input_strides[input_axis]));
                    }
                }
            }
            map.push(offset);
        }
        maps.push(map);
    }
    Ok((out_dims, count, maps))
}

fn gather(tensor: &Tensor, map: &[u64]) -> Vec<f32> {
    map.iter().map(|&index| tensor.data[index as usize]).collect()
}

fn f32_pair(a: &Tensor, b: &Tensor, _op_id: &str) -> Result<(Vec<u64>, usize, Vec<f32>, Vec<f32>), Diagnostic> {
    let (dims, count, maps) = broadcast_map(&[a, b])?;
    Ok((dims, count, gather(a, &maps[0]), gather(b, &maps[1])))
}

/// The fixed binary tree over a flat slice — reduction order of
/// `reduce_order: deterministic`.
enum ReduceKind {
    Sum,
    Max,
    Min,
}

fn tree_f32(values: &[f32], kind: &ReduceKind, op_id: &str) -> Result<f32, Diagnostic> {
    let mut level: Vec<f32> = values.to_vec();
    while level.len() > 1 {
        let mut next = Vec::with_capacity((level.len() + 1) / 2);
        let mut index = 0;
        while index + 1 < level.len() {
            let combined = match kind {
                ReduceKind::Sum => finish_float(op_id, level[index] + level[index + 1])?,
                ReduceKind::Max => level[index].max(level[index + 1]),
                ReduceKind::Min => level[index].min(level[index + 1]),
            };
            next.push(combined);
            index += 2;
        }
        if index < level.len() {
            next.push(level[index]);
        }
        level = next;
    }
    Ok(level[0])
}

fn tree_i64(values: &[i64], kind: &ReduceKind) -> i64 {
    let mut level = values.to_vec();
    while level.len() > 1 {
        let mut next = Vec::with_capacity((level.len() + 1) / 2);
        let mut index = 0;
        while index + 1 < level.len() {
            next.push(match kind {
                ReduceKind::Sum => level[index] + level[index + 1],
                ReduceKind::Max => level[index].max(level[index + 1]),
                ReduceKind::Min => level[index].min(level[index + 1]),
            });
            index += 2;
        }
        if index < level.len() {
            next.push(level[index]);
        }
        level = next;
    }
    level[0]
}

fn build_tensor(element: Element, dims: Vec<u64>, data: Vec<f32>) -> Result<Tensor, Diagnostic> {
    let expected = u64::try_from(data.len()).unwrap_or(u64::MAX);
    let product = dims.iter().fold(1u64, |acc, &d| acc.saturating_mul(d));
    if product != expected {
        return Err(diag(
            "NOVA7010",
            "tensor",
            format!("internal fault: produced {expected} elements for dims {dims:?} ({product})"),
        ));
    }
    Ok(Tensor { element, dims, data })
}

/// Splitmix64 — the seeded generator backing `rand.*`.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

const TWO_POW_53: f64 = 9007199254740992.0;

fn uniform_open01(state: &mut u64) -> f64 {
    (splitmix64(state) >> 11) as f64 * (1.0 / TWO_POW_53)
}

/// Seeds the random stream from the module's first seed resource, or
/// fails with `NOVA5017` (the validator guarantees one exists; this is
/// the executor's own safety net).
fn ensure_rng(state: &mut State<'_>, op_id: &str) -> Result<(), Diagnostic> {
    if state.rng.is_some() {
        return Ok(());
    }
    for resource in &state.module.resources {
        if resource.kind == nova_ir::value::ResourceKind::Seed {
            if let Some(seed) = resource.seed {
                state.rng = Some(seed);
                return Ok(());
            }
        }
    }
    Err(diag(
        "NOVA5017",
        format!("op[{op_id}]"),
        "a `rand.*` op ran but the module declares no seed resource",
    ))
}

fn take_const(state: &mut State<'_>, wanted_type: u32, op_id: &str) -> Result<usize, Diagnostic> {
    for index in 0..state.module.consts.len() {
        if !state.used_consts[index] && state.module.consts[index].type_id == wanted_type {
            state.used_consts[index] = true;
            return Ok(index);
        }
    }
    Err(diag(
        "NOVA7003",
        format!("op[{op_id}]"),
        format!("no unused constant of type id {wanted_type} is available for `{op_id}`"),
    ))
}

fn decode_scalar_const(
    bytes: &[u8],
    scalar: &Scalar,
    op_id: &str,
) -> Result<ScalarValue, Diagnostic> {
    let take_u16 = |bytes: &[u8], offset: usize| -> Result<u16, Diagnostic> {
        bytes
            .get(offset..offset + 2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]))
            .ok_or_else(|| diag("NOVA2104", format!("op[{op_id}]"), "the constant payload is truncated"))
    };
    let take_u32 = |bytes: &[u8], offset: usize| -> Result<u32, Diagnostic> {
        bytes
            .get(offset..offset + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .ok_or_else(|| diag("NOVA2104", format!("op[{op_id}]"), "the constant payload is truncated"))
    };
    let take_u64 = |bytes: &[u8], offset: usize| -> Result<u64, Diagnostic> {
        bytes
            .get(offset..offset + 8)
            .map(|b| {
                let mut buffer = [0u8; 8];
                buffer.copy_from_slice(b);
                u64::from_le_bytes(buffer)
            })
            .ok_or_else(|| diag("NOVA2104", format!("op[{op_id}]"), "the constant payload is truncated"))
    };
    let byte = |offset: usize| -> Result<u8, Diagnostic> {
        bytes.get(offset).copied().ok_or_else(|| {
            diag("NOVA2104", format!("op[{op_id}]"), "the constant payload is truncated")
        })
    };
    match scalar {
        Scalar::Bool => Ok(ScalarValue::Bool(byte(0)? != 0)),
        Scalar::I8 => Ok(ScalarValue::Int(byte(0)? as i8 as i64)),
        Scalar::U8 => Ok(ScalarValue::UInt(byte(0)? as u64)),
        Scalar::I16 | Scalar::U16 => {
            let raw = take_u16(bytes, 0)?;
            if matches!(scalar, Scalar::I16) {
                Ok(ScalarValue::Int(raw as i16 as i64))
            } else {
                Ok(ScalarValue::UInt(raw as u64))
            }
        }
        Scalar::I32 | Scalar::U32 => {
            let raw = take_u32(bytes, 0)?;
            if matches!(scalar, Scalar::I32) {
                Ok(ScalarValue::Int(raw as i32 as i64))
            } else {
                Ok(ScalarValue::UInt(raw as u64))
            }
        }
        Scalar::I64 => Ok(ScalarValue::Int(take_u64(bytes, 0)? as i64)),
        Scalar::U64 => Ok(ScalarValue::UInt(take_u64(bytes, 0)?)),
        Scalar::F32 => Ok(ScalarValue::Float(f64::from(f32::from_le_bytes(
            take_u32(bytes, 0)?.to_le_bytes(),
        )))),
        Scalar::F64 => {
            let raw = take_u64(bytes, 0)?;
            Ok(ScalarValue::Float(f64::from_bits(raw)))
        }
    }
}

fn decode_tensor_const(
    state: &State<'_>,
    index: usize,
    element: &Element,
    dims: &[u64],
    op_id: &str,
) -> Result<Tensor, Diagnostic> {
    let expected = checked_count(dims, op_id)? as u64;
    let width: u64 = match element {
        Element::I8 | Element::U8 => 1,
        Element::F32 | Element::I32 => 4,
        _ => {
            return Err(diag(
                "NOVA2006",
                format!("op[{op_id}]"),
                format!("const.tensor carries `{}` storage; the reference decodes f32/i8/u8/i32 only", element.as_str()),
            ))
        }
    };
    let bytes = &state.module.consts[index].bytes;
    let needed = expected
        .checked_mul(width)
        .ok_or_else(|| diag("NOVA2002", format!("op[{op_id}]"), "the constant payload size overflows"))?;
    if bytes.len() as u64 != needed {
        return Err(diag(
            "NOVA2104",
            format!("op[{op_id}]"),
            format!("the constant payload is {needed} bytes for the declared shape; it carries {}", bytes.len()),
        ));
    }
    let mut data = Vec::with_capacity(expected as usize);
    match element {
        Element::F32 => {
            for chunk in bytes.chunks_exact(4) {
                data.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
        }
        Element::I32 => {
            for chunk in bytes.chunks_exact(4) {
                data.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f32);
            }
        }
        Element::I8 => {
            for &byte in bytes {
                data.push(byte as i8 as i64 as f32);
            }
        }
        Element::U8 => {
            for &byte in bytes {
                data.push(byte as f32);
            }
        }
        _ => unreachable!("element checked above"),
    }
    Ok(Tensor { element: *element, dims: dims.to_vec(), data })
}

fn declared_tensor(
    state: &State<'_>,
    op: &OpInstance,
    slot: usize,
    op_id: &str,
) -> Result<(Element, Vec<u64>), Diagnostic> {
    let Some(&type_id) = op.results.get(slot) else {
        return Err(diag(
            "NOVA2104",
            format!("op[{op_id}]"),
            format!("result slot {slot} is absent"),
        ));
    };
    match concrete_dims(state.module, shape_of(state.module, type_id, op_id)?, &format!("op[{op_id}]")) {
        Ok(dims) => Ok((element_of(state.module, type_id, op_id)?, dims)),
        Err(diagnostics) => Err(diagnostics.into_iter().next().expect("one diagnostic")),
    }
}

fn shape_of<'m>(module: &'m nova_ir::module::Module, type_id: u32, op_id: &str) -> Result<&'m nova_ir::types::TensorShape, Diagnostic> {
    match module.types.get(type_id as usize) {
        Some(IrType::Tensor { shape, .. }) => Ok(shape),
        Some(_) => Err(diag(
            "NOVA2104",
            format!("op[{op_id}]"),
            format!("result type id {type_id} is not a tensor type"),
        )),
        None => Err(diag(
            "NOVA2029",
            format!("op[{op_id}]"),
            format!("result type id {type_id} is absent from the type table"),
        )),
    }
}

fn element_of(module: &nova_ir::module::Module, type_id: u32, op_id: &str) -> Result<Element, Diagnostic> {
    match module.types.get(type_id as usize) {
        Some(IrType::Tensor { element, .. }) => Ok(*element),
        _ => Err(diag(
            "NOVA2104",
            format!("op[{op_id}]"),
            format!("result type id {type_id} is not a tensor type"),
        )),
    }
}

fn declared_scalar_type(
    module: &nova_ir::module::Module,
    type_id: u32,
    op_id: &str,
) -> Result<Scalar, Diagnostic> {
    match module.types.get(type_id as usize) {
        Some(IrType::Scalar(scalar)) => Ok(*scalar),
        Some(_) => Err(diag(
            "NOVA2104",
            format!("op[{op_id}]"),
            format!("result type id {type_id} is not a scalar type"),
        )),
        None => Err(diag(
            "NOVA2029",
            format!("op[{op_id}]"),
            format!("result type id {type_id} is absent from the type table"),
        )),
    }
}

/// The `nova-tensor` route for f32 elementwise arithmetic on two
/// equal-shaped tensors (`NOVA VM → nova-tensor` delegation).
///
/// Criterion: both operands must be `f32` and the shapes must be
/// identical — broadcasting, integer lanes or any other element keep the
/// internal implementation (`f32_pair`/`broadcast_map` are untouched).
/// The semantics match the internal path exactly, including the
/// `NOVA7011` division-by-zero guard (`nova-tensor`'s `Div` lane does
/// not trap, so the guard is applied here, before routing) and the
/// `finish_float` trap on non-finite `add`/`sub`/`mul`/`div`/`neg`/`abs`
/// results; `min`/`max` pass through raw, as on the internal path.
/// A misroute is impossible by construction: when the route is not taken,
/// nothing about the internal path changes.
fn f32_binary_via_tensor(op_id: &str, a: &Tensor, b: &Tensor, which: &Arith2) -> Result<Tensor, Diagnostic> {
    let tensor_op = match which {
        Arith2::Add => ArithOp::Add,
        Arith2::Sub => ArithOp::Sub,
        Arith2::Mul => ArithOp::Mul,
        Arith2::Div => ArithOp::Div,
        Arith2::Min => ArithOp::Min,
        Arith2::Max => ArithOp::Max,
    };
    if matches!(which, Arith2::Div) && b.data.iter().any(|v| *v == 0.0) {
        return Err(diag(
            "NOVA7011",
            format!("op[{op_id}]"),
            "division by zero in a float lane",
        ));
    }
    let (data, _tier) = dispatch_arith(&a.data, Some(&b.data), tensor_op, Policy::Auto)?;
    let data = match which {
        Arith2::Add | Arith2::Sub | Arith2::Mul | Arith2::Div => data
            .into_iter()
            .map(|v| finish_float(op_id, v))
            .collect::<Result<Vec<_>, Diagnostic>>()?,
        Arith2::Min | Arith2::Max => data,
    };
    build_tensor(a.element, a.dims.clone(), data)
}

enum Arith2 {
    Add,
    Sub,
    Mul,
    Div,
    Min,
    Max,
}

fn elementwise_binary(
    op_id: &str,
    a: &Tensor,
    b: &Tensor,
    which: &Arith2,
) -> Result<Tensor, Diagnostic> {
    let lane_a = lane(&a.element, op_id)?;
    let lane_b = lane(&b.element, op_id)?;
    if matches!((&lane_a, &lane_b), (Lane::Int, Lane::Float) | (Lane::Float, Lane::Int)) {
        return Err(diag(
            "NOVA2101",
            format!("op[{op_id}]"),
            "a float and an integer lane differ on this operand; an explicit cast is required",
        ));
    }
    let out_element = a.element;
    // R2 — f32 lanes on identical shapes delegate to `nova-tensor`;
    // everything else (broadcast shapes, integer lanes, other elements)
    // keeps the internal implementation.
    if a.element == Element::F32 && b.element == Element::F32 && a.dims == b.dims {
        return f32_binary_via_tensor(op_id, a, b, which);
    }
    let (dims, count, data_a, data_b) = f32_pair(a, b, op_id)?;
    let mut data = Vec::with_capacity(count);
    match lane_a {
        Lane::Float => {
            for (x, y) in data_a.iter().zip(data_b.iter()) {
                let value = match which {
                    Arith2::Add => finish_float(op_id, x + y)?,
                    Arith2::Sub => finish_float(op_id, x - y)?,
                    Arith2::Mul => finish_float(op_id, x * y)?,
                    Arith2::Div => {
                        if *y == 0.0 {
                            return Err(diag(
                                "NOVA7011",
                                format!("op[{op_id}]"),
                                "division by zero in a float lane",
                            ));
                        }
                        finish_float(op_id, x / y)?
                    }
                    Arith2::Min => x.min(*y),
                    Arith2::Max => x.max(*y),
                };
                data.push(value);
            }
        }
        Lane::Int => {
            for (x, y) in data_a.iter().zip(data_b.iter()) {
                let (x, y) = (as_i64(*x), as_i64(*y));
                let overflow = || {
                    diag(
                        "NOVA2002",
                        format!("op[{op_id}]"),
                        "an integer lane overflowed its i64 accumulator",
                    )
                };
                let value = match which {
                    Arith2::Add => int_store(&out_element, x.checked_add(y).ok_or_else(overflow)?)?,
                    Arith2::Sub => int_store(&out_element, x.checked_sub(y).ok_or_else(overflow)?)?,
                    Arith2::Mul => int_store(&out_element, x.checked_mul(y).ok_or_else(overflow)?)?,
                    Arith2::Div => {
                        if y == 0 {
                            return Err(diag(
                                "NOVA7011",
                                format!("op[{op_id}]"),
                                "division by zero in an integer lane",
                            ));
                        }
                        int_store(&out_element, x / y)?
                    }
                    Arith2::Min => int_store(&out_element, x.min(y))?,
                    Arith2::Max => int_store(&out_element, x.max(y))?,
                };
                data.push(value);
            }
        }
    }
    build_tensor(out_element, dims, data)
}

fn elementwise_unary(op_id: &str, a: &Tensor, negate: bool, absolute: bool) -> Result<Tensor, Diagnostic> {
    let lane_a = lane(&a.element, op_id)?;
    let out_element = a.element;
    // R2 — f32 lanes delegate `neg`/`abs` to `nova-tensor`
    // (`Policy::Auto`); both ops are bitwise-exact there, so a misroute
    // cannot occur by construction. The internal path below serves every
    // other case.
    if a.element == Element::F32 && (negate ^ absolute) {
        let tensor_op = if negate { ArithOp::Neg } else { ArithOp::Abs };
        let (data, _tier) = dispatch_arith(&a.data, None, tensor_op, Policy::Auto)?;
        let data = data
            .into_iter()
            .map(|v| finish_float(op_id, v))
            .collect::<Result<Vec<_>, Diagnostic>>()?;
        return build_tensor(a.element, a.dims.clone(), data);
    }
    let mut data = Vec::with_capacity(a.data.len());
    match lane_a {
        Lane::Float => {
            for &x in &a.data {
                let value = if negate {
                    -x
                } else if absolute {
                    x.abs()
                } else {
                    x
                };
                data.push(finish_float(op_id, value)?);
            }
        }
        Lane::Int => {
            for &x in &a.data {
                let x = as_i64(x);
                let value = if negate {
                    x.checked_neg().ok_or_else(|| {
                        diag("NOVA2002", format!("op[{op_id}]"), "negation overflows an integer lane")
                    })?
                } else if absolute {
                    x.abs()
                } else {
                    x
                };
                data.push(int_store(&out_element, value)?);
            }
        }
    }
    build_tensor(out_element, a.dims.clone(), data)
}

fn compare_binary(a: &Tensor, b: &Tensor, op_id: &str, cmp: &str) -> Result<Tensor, Diagnostic> {
    let lane_a = lane(&a.element, op_id)?;
    let lane_b = lane(&b.element, op_id)?;
    if matches!((&lane_a, &lane_b), (Lane::Int, Lane::Float) | (Lane::Float, Lane::Int)) {
        return Err(diag(
            "NOVA2101",
            format!("op[{op_id}]"),
            "a float and an integer lane differ on this operand; an explicit cast is required",
        ));
    }
    let (dims, count, data_a, data_b) = f32_pair(a, b, op_id)?;
    let mut data = Vec::with_capacity(count);
    match lane_a {
        Lane::Float => {
            for (x, y) in data_a.iter().zip(data_b.iter()) {
                data.push(compare(x, y, cmp));
            }
        }
        Lane::Int => {
            for (x, y) in data_a.iter().zip(data_b.iter()) {
                data.push(compare(&as_i64(*x), &as_i64(*y), cmp));
            }
        }
    }
    build_tensor(Element::F32, dims, data)
}

fn compare<T: PartialOrd + PartialEq>(x: &T, y: &T, cmp: &str) -> f32 {
    let result = match cmp {
        "eq" => x == y,
        "ne" => x != y,
        "lt" => x < y,
        "le" => x <= y,
        "gt" => x > y,
        "ge" => x >= y,
        _ => false,
    };
    if result {
        1.0
    } else {
        0.0
    }
}

fn select_cond(cond: &Tensor, a: &Tensor, b: &Tensor, op_id: &str) -> Result<Tensor, Diagnostic> {
    let (dims, count, maps) = broadcast_map(&[cond, a, b])?;
    let cond_data = gather(cond, &maps[0]);
    let a_data = gather(a, &maps[1]);
    let b_data = gather(b, &maps[2]);
    let out_element = a.element;
    let mut data = Vec::with_capacity(count);
    match lane(&a.element, op_id)? {
        Lane::Float => {
            for index in 0..count {
                let pick_a = cond_data[index] != 0.0;
                data.push(finish_float(op_id, if pick_a { a_data[index] } else { b_data[index] })?);
            }
        }
        Lane::Int => {
            for index in 0..count {
                let pick_a = cond_data[index] != 0.0;
                data.push(int_store(&out_element, if pick_a { as_i64(a_data[index]) } else { as_i64(b_data[index]) })?);
            }
        }
    }
    build_tensor(out_element, dims, data)
}

fn reduce_all(
    op_id: &str,
    input: &Tensor,
    kind: &ReduceKind,
    as_mean: bool,
) -> Result<Tensor, Diagnostic> {
    if input.data.is_empty() {
        return Err(diag(
            "NOVA7011",
            format!("op[{op_id}]"),
            "a reduction over an empty tensor is undefined",
        ));
    }
    match lane(&input.element, op_id)? {
        Lane::Float => {
            // R2 — the float reduction is delegated to `nova-tensor`
            // (`Policy::Auto`, `reduce.sum`/`reduce.mean`); the mean keeps
            // the VM's own divide-by-count semantics, exactly where it was.
            // Summation is `nova-tensor`'s order (SSE2/AVX2 partial
            // accumulators where the host has them), which can differ from
            // the internal fixed binary tree in the last ULP for
            // non-integer sums; integer-valued inputs are exact and
            // bitwise-identical. `finish_float` traps non-finite results,
            // as before. Max/min reductions stay on the internal path.
            let (summed, _tier) = dispatch_reduce(&input.data, ReduceOp::Sum, Policy::Auto)?;
            let value = if as_mean {
                let count = input.data.len() as f32;
                finish_float(op_id, summed / count)?
            } else {
                finish_float(op_id, summed)?
            };
            build_tensor(input.element, Vec::new(), vec![value])
        }
        Lane::Int => {
            let values: Vec<i64> = input.data.iter().map(|&v| as_i64(v)).collect();
            let value = tree_i64(&values, kind);
            let value = if as_mean {
                value / input.data.len() as i64
            } else {
                value
            };
            int_store(&input.element, value).map(|v| Tensor {
                element: input.element,
                dims: Vec::new(),
                data: vec![v],
            })
        }
    }
}

fn reduce_arg(input: &Tensor, op_id: &str, find_max: bool) -> Result<ScalarValue, Diagnostic> {
    if input.data.is_empty() {
        return Err(diag(
            "NOVA7011",
            format!("op[{op_id}]"),
            "arg* over an empty tensor is undefined",
        ));
    }
    match lane(&input.element, op_id)? {
        Lane::Float => {
            // R7 — the f32 lane delegates to `nova-tensor` (single source of
            // semantics — first-max / first-min, strict `>`/`<`). The tier is
            // always Scalar; a refused forced SIMD tier propagates the
            // diagnostic rather than silently degrading to Scalar.
            let index = if find_max {
                nova_tensor::dispatch_reduce_argmax(&input.data, nova_tensor::Policy::Auto)
                    .map_err(|d| d.with_path(format!("op[{op_id}]")))?
                    .0
            } else {
                nova_tensor::dispatch_reduce_argmin(&input.data, nova_tensor::Policy::Auto)
                    .map_err(|d| d.with_path(format!("op[{op_id}]")))?
                    .0
            };
            Ok(ScalarValue::Int(i64::try_from(index).unwrap_or(i64::MAX)))
        }
        // Integer lanes remain the reference interpreter's own fold —
        // `nova-tensor` has no integer lane (f32 lanes only), so there is
        // nothing to delegate to there. Semantics are the same reference
        // semantics (first-max / first-min, strict `>`/`<`).
        Lane::Int => {
            let mut best = 0usize;
            let mut best_value = as_i64(input.data[0]);
            for (index, &value) in input.data.iter().enumerate().skip(1) {
                let value = as_i64(value);
                let better = if find_max { value > best_value } else { value < best_value };
                if better {
                    best = index;
                    best_value = value;
                }
            }
            Ok(ScalarValue::Int(i64::try_from(best).unwrap_or(i64::MAX)))
        }
    }
}

fn activations(op_id: &str, input: &Tensor, which: &str) -> Result<Tensor, Diagnostic> {
    if matches!(lane(&input.element, op_id)?, Lane::Int) {
        return Err(diag(
            "NOVA2104",
            format!("op[{op_id}]"),
            "the activation ops compute on f32 lanes; insert an explicit cast",
        ));
    }
    let mut data = Vec::with_capacity(input.data.len());
    for &x in &input.data {
        let value = match which {
            "relu" => finish_float(op_id, x.max(0.0))?,
            "gelu" => {
                let inner = 0.797_884_560_802_865_4_f32 * (x + 0.044_715 * x * x * x);
                finish_float(op_id, 0.5 * x * (1.0 + inner.tanh()))?
            }
            "silu" => finish_float(op_id, x / (1.0 + (-x).exp()))?,
            "sigmoid" => finish_float(op_id, sigmoid_stable(x))?,
            "tanh" => finish_float(op_id, x.tanh())?,
            "softmax" => unreachable!("softmax is handled separately"),
            _ => {
                return Err(diag(
                    "NOVA5010",
                    format!("op[{op_id}]"),
                    format!("the activation `{which}` is not registered"),
                ))
            }
        };
        data.push(value);
    }
    build_tensor(input.element, input.dims.clone(), data)
}

fn sigmoid_stable(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

fn softmax(op_id: &str, input: &Tensor) -> Result<Tensor, Diagnostic> {
    if matches!(lane(&input.element, op_id)?, Lane::Int) {
        return Err(diag(
            "NOVA2104",
            format!("op[{op_id}]"),
            "softmax computes on f32 lanes; insert an explicit cast",
        ));
    }
    let max = tree_f32(&input.data, &ReduceKind::Max, op_id)?;
    let mut exps = Vec::with_capacity(input.data.len());
    for &x in &input.data {
        let value = finish_float(op_id, (x - max).exp())?;
        exps.push(value);
    }
    let total = tree_f32(&exps, &ReduceKind::Sum, op_id)?;
    let mut data = Vec::with_capacity(exps.len());
    for &value in &exps {
        data.push(finish_float(op_id, value / total)?);
    }
    build_tensor(input.element, input.dims.clone(), data)
}

fn cast_to_f32(op_id: &str, input: &Tensor) -> Result<Tensor, Diagnostic> {
    let data: Vec<f32> = match lane(&input.element, op_id)? {
        Lane::Float => input.data.clone(),
        Lane::Int => input.data.clone(),
    };
    build_tensor(Element::F32, input.dims.clone(), data)
}

fn cast_to_i32(op_id: &str, input: &Tensor) -> Result<Tensor, Diagnostic> {
    let mut data = Vec::with_capacity(input.data.len());
    match lane(&input.element, op_id)? {
        Lane::Float => {
            for &x in &input.data {
                if !x.is_finite() {
                    return Err(diag(
                        "NOVA7011",
                        format!("op[{op_id}]"),
                        "cast.to_i32 of a non-finite value",
                    ));
                }
                let truncated = x.trunc() as i64;
                data.push(int_store(&Element::I32, truncated)?);
            }
        }
        Lane::Int => {
            for &x in &input.data {
                data.push(int_store(&Element::I32, as_i64(x))?);
            }
        }
    }
    build_tensor(Element::I32, input.dims.clone(), data)
}

fn rand_tensor(state: &mut State<'_>, op_id: &str, element: &Element, dims: Vec<u64>, normal: bool) -> Result<Tensor, Diagnostic> {
    lane(element, op_id)?;
    if *element != Element::F32 {
        return Err(diag(
            "NOVA2006",
            format!("op[{op_id}]"),
            "rand.* produces f32 tensors; the declared result element must be f32",
        ));
    }
    let count = checked_count(&dims, op_id)?;
    ensure_rng(state, op_id)?;
    let mut data = Vec::with_capacity(count);
    for _ in 0..count {
        if normal {
            let value = match state.rng_spare.take() {
                Some(spare) => spare,
                None => {
                    let rng = state.rng.as_mut().expect("rng seeded by ensure_rng");
                    let u1 = uniform_open01(rng).max(1e-12);
                    let u2 = uniform_open01(rng);
                    let magnitude = (-2.0 * u1.ln()).sqrt();
                    let z0 = magnitude * (2.0 * PI as f64 * u2).cos();
                    state.rng_spare = Some((magnitude * (2.0 * PI as f64 * u2).sin()) as f32);
                    z0 as f32
                }
            };
            data.push(finish_float(op_id, value)?);
        } else {
            let rng = state.rng.as_mut().expect("rng seeded by ensure_rng");
            let value = uniform_open01(rng) as f32;
            data.push(finish_float(op_id, value)?);
        }
    }
    Ok(Tensor { element: Element::F32, dims, data })
}

fn const_scalar_op(state: &mut State<'_>, op: &OpInstance, op_id: &str) -> Result<Vec<Value>, Vec<Diagnostic>> {
    let Some(&result_type) = op.results.first() else {
        return Err(vec![diag("NOVA2104", format!("op[{op_id}]"), "const.scalar declares no result")]);
    };
    let scalar = declared_scalar_type(state.module, result_type, op_id)
        .map_err(|d| vec![d])?;
    let index = take_const(state, result_type, op_id).map_err(|d| vec![d])?;
    let value = decode_scalar_const(&state.module.consts[index].bytes, &scalar, op_id).map_err(|d| vec![d])?;
    Ok(vec![Value::Scalar(value)])
}

fn const_shape_op(state: &mut State<'_>, op: &OpInstance, op_id: &str) -> Result<Vec<Value>, Vec<Diagnostic>> {
    let Some(&result_type) = op.results.first() else {
        return Err(vec![diag("NOVA2104", format!("op[{op_id}]"), "const.shape declares no result")]);
    };
    let index = take_const(state, result_type, op_id).map_err(|d| vec![d])?;
    let bytes = &state.module.consts[index].bytes;
    if bytes.len() % 8 != 0 {
        return Err(vec![diag(
            "NOVA2104",
            format!("op[{op_id}]"),
            "a const.shape payload is a sequence of u64 extents; its length is not a multiple of 8",
        )]);
    }
    let dims: Vec<u64> = bytes
        .chunks_exact(8)
        .map(|chunk| u64::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7]]))
        .collect();
    Ok(vec![Value::Shape(dims)])
}

fn const_tensor_op(state: &mut State<'_>, op: &OpInstance, op_id: &str) -> Result<Vec<Value>, Vec<Diagnostic>> {
    let Some(&result_type) = op.results.first() else {
        return Err(vec![diag("NOVA2104", format!("op[{op_id}]"), "const.tensor declares no result")]);
    };
    let (element, dims) = declared_tensor(state, op, 0, op_id).map_err(|d| vec![d])?;
    let index = take_const(state, result_type, op_id).map_err(|d| vec![d])?;
    let tensor = decode_tensor_const(state, index, &element, &dims, op_id).map_err(|d| vec![d])?;
    Ok(vec![Value::Tensor(tensor)])
}

fn resolve_operands(
    state: &mut State<'_>,
    op: &OpInstance,
    op_id: &str,
    op_path: &str,
) -> Result<Vec<Value>, Vec<Diagnostic>> {
    let mut operands = Vec::with_capacity(op.operands.len());
    for &type_id in &op.operands {
        match resolve_arena(&mut state.arena, type_id) {
            Some(value) => operands.push(value),
            None => {
                return Err(vec![diag(
                    "NOVA7003",
                    op_path.to_owned(),
                    format!("the operand of `{op_id}` (type id {type_id}) does not resolve to any produced value; the cross-region data flow is invalid"),
                )])
            }
        }
    }
    Ok(operands)
}

fn reshape(state: &State<'_>, op: &OpInstance, op_id: &str, input: Tensor) -> Result<Tensor, Diagnostic> {
    let (_, dims) = declared_tensor(state, op, 0, op_id)?;
    let product = |dims: &[u64]| dims.iter().try_fold(1u64, |acc, &d| acc.checked_mul(d));
    if product(&input.dims) != product(&dims) {
        return Err(diag(
            "NOVA2107",
            format!("op[{op_id}]"),
            "reshape cannot change the element count",
        ));
    }
    Ok(Tensor { element: input.element, dims, data: input.data })
}

fn slice_prefix(state: &State<'_>, op: &OpInstance, op_id: &str, input: Tensor) -> Result<Tensor, Diagnostic> {
    let (_, dims) = declared_tensor(state, op, 0, op_id)?;
    if dims.len() != input.dims.len() {
        return Err(diag(
            "NOVA2107",
            format!("op[{op_id}]"),
            "the leading-box slice preserves the rank of its input",
        ));
    }
    let count = checked_count(&dims, op_id)?;
    let out_strides = strides(&dims);
    let in_strides = strides(&input.dims);
    let mut data = Vec::with_capacity(count);
    for index in 0..(count as u64) {
        let mut offset = 0u64;
        for axis in 0..dims.len() {
            let coord = (index / out_strides[axis]) % dims[axis];
            if coord >= input.dims[axis] {
                return Err(diag(
                    "NOVA2107",
                    format!("op[{op_id}]"),
                    format!("the leading-box slice of extent {} does not fit axis {axis} of extent {}", dims[axis], input.dims[axis]),
                ));
            }
            offset += coord * in_strides[axis];
        }
        data.push(input.data[offset as usize]);
    }
    Ok(Tensor { element: input.element, dims, data })
}

fn transpose(input: Tensor) -> Tensor {
    let mut dims = input.dims.clone();
    dims.reverse();
    let count = input.data.len();
    let out_strides = strides(&dims);
    let in_strides = strides(&input.dims);
    let mut data = Vec::with_capacity(count);
    for index in 0..(count as u64) {
        let mut offset = 0u64;
        for axis in 0..dims.len() {
            let coord = (index / out_strides[axis]) % dims[axis];
            let in_axis = input.dims.len() - 1 - axis;
            offset += coord * in_strides[in_axis];
        }
        data.push(input.data[offset as usize]);
    }
    Tensor { element: input.element, dims, data }
}

fn expand(state: &State<'_>, op: &OpInstance, op_id: &str, input: Tensor) -> Result<Tensor, Diagnostic> {
    let (_, dims) = declared_tensor(state, op, 0, op_id)?;
    if input.dims.len() > dims.len() {
        return Err(diag(
            "NOVA2107",
            format!("op[{op_id}]"),
            "expand can only add leading and size-1 dimensions",
        ));
    }
    let rank_gap = dims.len() - input.dims.len();
    let in_strides = strides(&input.dims);
    let count = checked_count(&dims, op_id)?;
    let mut data = Vec::with_capacity(count);
    let out_strides = strides(&dims);
    for index in 0..(count as u64) {
        let mut offset = 0u64;
        for axis in 0..dims.len() {
            let coord = (index / out_strides[axis]) % dims[axis];
            let input_axis = axis as i64 - rank_gap as i64;
            if input_axis >= 0 {
                let input_axis = input_axis as usize;
                if input.dims[input_axis] != 1 {
                    if input.dims[input_axis] != dims[axis] {
                        return Err(diag(
                            "NOVA2107",
                            format!("op[{op_id}]"),
                            format!("axis {axis} cannot expand from {} to {}", input.dims[input_axis], dims[axis]),
                        ));
                    }
                    offset += coord * in_strides[input_axis];
                }
            }
        }
        data.push(input.data[offset as usize]);
    }
    Ok(Tensor { element: input.element, dims, data })
}

fn concat(state: &State<'_>, op: &OpInstance, op_id: &str, a: Tensor, b: Tensor) -> Result<Tensor, Diagnostic> {
    if a.element != b.element {
        return Err(diag(
            "NOVA2006",
            format!("op[{op_id}]"),
            "shape.concat requires both operands to carry the same storage element",
        ));
    }
    if a.dims.len() != b.dims.len() {
        return Err(diag(
            "NOVA2107",
            format!("op[{op_id}]"),
            "shape.concat requires both operands to carry the same rank",
        ));
    }
    let differing = a.dims.iter().zip(b.dims.iter()).position(|(x, y)| x != y);
    let Some(axis) = differing else {
        return Err(diag(
            "NOVA2107",
            format!("op[{op_id}]"),
            "the two inputs of shape.concat are identical; the axis to concatenate on is not defined",
        ));
    };
    for (index, (x, y)) in a.dims.iter().zip(b.dims.iter()).enumerate() {
        if index != axis && x != y {
            return Err(diag(
                "NOVA2107",
                format!("op[{op_id}]"),
                format!("axis {index} differs between the operands but is not the inferred concatenation axis {axis}"),
            ));
        }
    }
    let (_, dims) = declared_tensor(state, op, 0, op_id)?;
    let mut expected = a.dims.clone();
    expected[axis] = expected[axis].saturating_add(b.dims[axis]);
    if dims != expected {
        return Err(diag(
            "NOVA2107",
            format!("op[{op_id}]"),
            format!("the declared result shape is {dims:?}; the inputs concatenate to {expected:?}"),
        ));
    }
    let count = checked_count(&dims, op_id)?;
    let out_strides = strides(&dims);
    let (in_a_strides, in_b_strides) = (strides(&a.dims), strides(&b.dims));
    let mut data = Vec::with_capacity(count);
    for index in 0..(count as u64) {
        let mut offset = 0u64;
        let mut from_b = false;
        for ax in 0..dims.len() {
            let coord = (index / out_strides[ax]) % dims[ax];
            if ax == axis {
                if coord >= a.dims[axis] {
                    from_b = true;
                    offset += (coord - a.dims[axis]) * in_b_strides[ax];
                } else {
                    offset += coord * in_a_strides[ax];
                }
            } else {
                offset += coord * in_a_strides[ax];
            }
        }
        let source = if from_b { &b } else { &a };
        data.push(source.data[offset as usize]);
    }
    Ok(Tensor { element: a.element, dims, data })
}

/// The entry point for one operation's semantics. `path` is the dotted
/// path of the containing region (used in diagnostics and trace).
pub(crate) fn eval_op(
    state: &mut State<'_>,
    op: &OpInstance,
    path: &str,
) -> Result<Vec<Value>, Vec<Diagnostic>> {
    let op_id = op.op_id.as_str();

    // Resource ops are never executable by the reference: it loads no
    // artefacts. The code is the registered "required external artefact is
    // unavailable".
    if op_id.starts_with("resource.") {
        return Err(vec![diag(
            "NOVA7006",
            path.to_owned(),
            format!("the reference interpreter never loads artefacts; `{op_id}` cannot be executed"),
        )]);
    }

    let operands = resolve_operands(state, op, op_id, path)?;

    fn operand(operands: &[Value], slot: usize, op_id: &str) -> Result<Value, Diagnostic> {
        operands.get(slot).cloned().ok_or_else(|| {
            diag(
                "NOVA2104",
                format!("op[{op_id}]"),
                format!("`{op_id}` requires operand {slot}, but the operation instance declares fewer"),
            )
        })
    }

    macro_rules! expect_tensor {
        ($slot:expr) => {
            tensor(operand(&operands, $slot, op_id).map_err(|d| vec![d])?, op_id, $slot).map_err(|d| vec![d])?
        };
    }

    match op_id {
        "const.scalar" => const_scalar_op(state, op, op_id),
        "const.shape" => const_shape_op(state, op, op_id),
        "const.tensor" => const_tensor_op(state, op, op_id),

        "shape.reshape" => {
            let input = expect_tensor!(0);
            Ok(vec![Value::Tensor(reshape(state, op, op_id, input).map_err(|d| vec![d])?)])
        }
        "shape.slice" => {
            let input = expect_tensor!(0);
            Ok(vec![Value::Tensor(slice_prefix(state, op, op_id, input).map_err(|d| vec![d])?)])
        }
        "shape.transpose" => {
            let input = expect_tensor!(0);
            Ok(vec![Value::Tensor(transpose(input))])
        }
        "shape.expand" => {
            let input = expect_tensor!(0);
            Ok(vec![Value::Tensor(expand(state, op, op_id, input).map_err(|d| vec![d])?)])
        }
        "shape.concat" => {
            let a = expect_tensor!(0);
            let b = expect_tensor!(1);
            Ok(vec![Value::Tensor(concat(state, op, op_id, a, b).map_err(|d| vec![d])?)])
        }

        "arith.add" => Ok(vec![Value::Tensor(elementwise_binary(op_id, &expect_tensor!(0), &expect_tensor!(1), &Arith2::Add).map_err(|d| vec![d])?)]),
        "arith.sub" => Ok(vec![Value::Tensor(elementwise_binary(op_id, &expect_tensor!(0), &expect_tensor!(1), &Arith2::Sub).map_err(|d| vec![d])?)]),
        "arith.mul" => Ok(vec![Value::Tensor(elementwise_binary(op_id, &expect_tensor!(0), &expect_tensor!(1), &Arith2::Mul).map_err(|d| vec![d])?)]),
        "arith.div" => Ok(vec![Value::Tensor(elementwise_binary(op_id, &expect_tensor!(0), &expect_tensor!(1), &Arith2::Div).map_err(|d| vec![d])?)]),
        "arith.neg" => Ok(vec![Value::Tensor(elementwise_unary(op_id, &expect_tensor!(0), true, false).map_err(|d| vec![d])?)]),
        "arith.abs" => Ok(vec![Value::Tensor(elementwise_unary(op_id, &expect_tensor!(0), false, true).map_err(|d| vec![d])?)]),
        "arith.min" => Ok(vec![Value::Tensor(elementwise_binary(op_id, &expect_tensor!(0), &expect_tensor!(1), &Arith2::Min).map_err(|d| vec![d])?)]),
        "arith.max" => Ok(vec![Value::Tensor(elementwise_binary(op_id, &expect_tensor!(0), &expect_tensor!(1), &Arith2::Max).map_err(|d| vec![d])?)]),

        "cmp.eq" => Ok(vec![Value::Tensor(compare_binary(&expect_tensor!(0), &expect_tensor!(1), op_id, "eq").map_err(|d| vec![d])?)]),
        "cmp.ne" => Ok(vec![Value::Tensor(compare_binary(&expect_tensor!(0), &expect_tensor!(1), op_id, "ne").map_err(|d| vec![d])?)]),
        "cmp.lt" => Ok(vec![Value::Tensor(compare_binary(&expect_tensor!(0), &expect_tensor!(1), op_id, "lt").map_err(|d| vec![d])?)]),
        "cmp.le" => Ok(vec![Value::Tensor(compare_binary(&expect_tensor!(0), &expect_tensor!(1), op_id, "le").map_err(|d| vec![d])?)]),
        "cmp.gt" => Ok(vec![Value::Tensor(compare_binary(&expect_tensor!(0), &expect_tensor!(1), op_id, "gt").map_err(|d| vec![d])?)]),
        "cmp.ge" => Ok(vec![Value::Tensor(compare_binary(&expect_tensor!(0), &expect_tensor!(1), op_id, "ge").map_err(|d| vec![d])?)]),
        "select.cond" => Ok(vec![Value::Tensor(
            select_cond(&expect_tensor!(0), &expect_tensor!(1), &expect_tensor!(2), op_id).map_err(|d| vec![d])?,
        )]),

        "reduce.sum" => Ok(vec![Value::Tensor(reduce_all(op_id, &expect_tensor!(0), &ReduceKind::Sum, false).map_err(|d| vec![d])?)]),
        "reduce.mean" => Ok(vec![Value::Tensor(reduce_all(op_id, &expect_tensor!(0), &ReduceKind::Sum, true).map_err(|d| vec![d])?)]),
        "reduce.max" => Ok(vec![Value::Tensor(reduce_all(op_id, &expect_tensor!(0), &ReduceKind::Max, false).map_err(|d| vec![d])?)]),
        "reduce.min" => Ok(vec![Value::Tensor(reduce_all(op_id, &expect_tensor!(0), &ReduceKind::Min, false).map_err(|d| vec![d])?)]),
        "reduce.argmax" => Ok(vec![Value::Scalar(reduce_arg(&expect_tensor!(0), op_id, true).map_err(|d| vec![d])?)]),
        "reduce.argmin" => Ok(vec![Value::Scalar(reduce_arg(&expect_tensor!(0), op_id, false).map_err(|d| vec![d])?)]),

        "act.relu" => Ok(vec![Value::Tensor(activations(op_id, &expect_tensor!(0), "relu").map_err(|d| vec![d])?)]),
        "act.gelu" => Ok(vec![Value::Tensor(activations(op_id, &expect_tensor!(0), "gelu").map_err(|d| vec![d])?)]),
        "act.silu" => Ok(vec![Value::Tensor(activations(op_id, &expect_tensor!(0), "silu").map_err(|d| vec![d])?)]),
        "act.sigmoid" => Ok(vec![Value::Tensor(activations(op_id, &expect_tensor!(0), "sigmoid").map_err(|d| vec![d])?)]),
        "act.tanh" => Ok(vec![Value::Tensor(activations(op_id, &expect_tensor!(0), "tanh").map_err(|d| vec![d])?)]),
        "act.softmax" => Ok(vec![Value::Tensor(softmax(op_id, &expect_tensor!(0)).map_err(|d| vec![d])?)]),

        "cast.to_f32" => Ok(vec![Value::Tensor(cast_to_f32(op_id, &expect_tensor!(0)).map_err(|d| vec![d])?)]),
        "cast.to_i32" => Ok(vec![Value::Tensor(cast_to_i32(op_id, &expect_tensor!(0)).map_err(|d| vec![d])?)]),
        "cast.to_storage" => {
            let input = expect_tensor!(0);
            Ok(vec![Value::Tensor(input)])
        }

        "rand.uniform" => {
            let (element, dims) = declared_tensor(state, op, 0, op_id).map_err(|d| vec![d])?;
            Ok(vec![Value::Tensor(rand_tensor(state, op_id, &element, dims, false).map_err(|d| vec![d])?)])
        }
        "rand.normal" => {
            let (element, dims) = declared_tensor(state, op, 0, op_id).map_err(|d| vec![d])?;
            Ok(vec![Value::Tensor(rand_tensor(state, op_id, &element, dims, true).map_err(|d| vec![d])?)])
        }

        "mem.alloc" => {
            let size = scalar(operand(&operands, 0, op_id).map_err(|d| vec![d])?, op_id, 0).map_err(|d| vec![d])?;
            let size = match size {
                ScalarValue::Int(v) => v,
                ScalarValue::UInt(v) => i64::try_from(v).unwrap_or(i64::MAX),
                ScalarValue::Float(v) => v as i64,
                ScalarValue::Bool(v) => i64::from(v),
            };
            if size < 0 {
                return Err(vec![diag("NOVA2002", format!("op[{op_id}]"), "mem.alloc's size is negative")]);
            }
            if size as u64 > MAX_BUFFER_BYTES {
                return Err(vec![diag(
                    "NOVA2002",
                    format!("op[{op_id}]"),
                    format!("mem.alloc requested {size} bytes; the reference bound is {MAX_BUFFER_BYTES} bytes"),
                )]);
            }
            if state.alloc_bytes.saturating_add(size as u64) > state.module.capabilities.budget_mem_bytes {
                return Err(vec![diag(
                    "NOVA4021",
                    format!("op[{op_id}]"),
                    "mem.alloc's charge exceeds the module's declared capability budget",
                )]);
            }
            state.alloc_bytes += size as u64;
            let id = state.buffer_counter;
            state.buffer_counter += 1;
            Ok(vec![Value::Buffer(Buffer { id, bytes: vec![0u8; size as usize] })])
        }
        "mem.free" => {
            let _ = buffer(operand(&operands, 0, op_id).map_err(|d| vec![d])?, op_id, 0).map_err(|d| vec![d])?;
            Ok(Vec::new())
        }
        "mem.copy" => {
            let a = buffer(operand(&operands, 0, op_id).map_err(|d| vec![d])?, op_id, 0).map_err(|d| vec![d])?;
            let b = buffer(operand(&operands, 1, op_id).map_err(|d| vec![d])?, op_id, 1).map_err(|d| vec![d])?;
            if a.bytes.len() != b.bytes.len() {
                return Err(vec![diag(
                    "NOVA2104",
                    format!("op[{op_id}]"),
                    "mem.copy requires both buffers to carry the same length",
                )]);
            }
            let id = state.buffer_counter;
            state.buffer_counter += 1;
            Ok(vec![Value::Buffer(Buffer { id, bytes: a.bytes })])
        }
        "mem.view" => {
            let a = buffer(operand(&operands, 0, op_id).map_err(|d| vec![d])?, op_id, 0).map_err(|d| vec![d])?;
            let id = state.buffer_counter;
            state.buffer_counter += 1;
            Ok(vec![Value::Buffer(Buffer { id, bytes: a.bytes })])
        }

        // Everything else — accepted by the validator, not implemented by
        // the reference, or unknown to it — is rejected with a registered
        // code. Never a skip, never a panic.
        _ => Err(vec![diag(
            "NOVA5010",
            path.to_owned(),
            format!("the operation `{op_id}` is not implemented by the reference interpreter"),
        )]),
    }
}
