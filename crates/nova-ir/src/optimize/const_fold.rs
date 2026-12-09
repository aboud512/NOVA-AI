//! `OP-CONST` — constant folding.
//!
//! Folds an `arith.*` op whose operand slots resolve to **constants** into
//! the computed constant, and replaces the op with the matching
//! `const.tensor` / `const.scalar` op.
//!
//! # Why the fold simulates the interpreter
//!
//! The IR carries no SSA wiring: an operand names a *type id*, and the
//! interpreter resolves it to a value by consumption order. A fold that
//! guessed the wiring would fold the wrong operands. This pass therefore
//! walks the function's ops in the interpreter's own execution order and
//! reproduces its resolution rule (constants are claimed first-come
//! first-served; operands take the least-used, oldest matching value), so
//! the folded value is the value the interpreter would have computed.
//!
//! # When a fold is allowed
//!
//! A rewrite changes the arena: the folded op no longer *reads* the
//! values its operands pointed at, so a later op that reads those types
//! could resolve to a different value. The fold is therefore performed
//! **only when no later op of the function reads either operand's type** —
//! the condition under which the rewrite provably changes nothing the
//! interpreter can observe. Otherwise the op is left alone.
//!
//! # Correctness obligation (COMPILER_SPEC.md §5)
//!
//! Folded values bit-identical to interpreted evaluation. The tests
//! execute the unfolded and the folded module through `nova-vm` and
//! compare the results.
//!
//! # What this pass does not do
//!
//! No constant propagation across ops; no mixed-lane folds (a float lane
//! and an integer lane never fold together); no fold of a shape with
//! symbolic dimensions; no fold of a value that is not finite.

use nova_errors::Diagnostic;

use crate::module::{ConstantDecl, Module, OpInstance};
use crate::types::{Element, IrType, Scalar};

/// The lanes this pass folds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lane {
    Float,
    Int,
}

/// A value the fold knows exactly.
#[derive(Debug, Clone)]
enum Known {
    /// A constant's payload, with the lane it is stored in.
    Constant { bytes: Vec<u8>, lane: Lane },
    /// A computed value the fold does not know.
    Unknown,
}

/// One entry of the simulated arena.
#[derive(Debug, Clone)]
struct Entry {
    /// The type id the value carries.
    type_id: u32,
    /// The value.
    value: Known,
    /// How many times the value has been read.
    uses: u64,
}

/// The ops of a function, in the interpreter's execution order, with the
/// region path they live in (the path indexes `function.regions` and,
/// recursively, each region's own `regions`).
fn ordered_ops(function: &crate::module::Function) -> Vec<(Vec<usize>, usize)> {
    fn walk(
        region: &crate::module::Region,
        path: &mut Vec<usize>,
        out: &mut Vec<(Vec<usize>, usize)>,
    ) {
        for index in 0..region.ops.len() {
            out.push((path.clone(), index));
        }
        for (index, child) in region.regions.iter().enumerate() {
            path.push(index);
            walk(child, path, out);
            path.pop();
        }
    }
    let mut out = Vec::new();
    for (index, region) in function.regions.iter().enumerate() {
        let mut path = vec![index];
        walk(region, &mut path, &mut out);
    }
    out
}

/// The lane and the type of a type id.
fn lane_of(module: &Module, type_id: u32) -> Option<(Lane, IrType)> {
    match module.types.get(type_id as usize)? {
        IrType::Scalar(scalar) => Some((lane_of_scalar(scalar), IrType::Scalar(*scalar))),
        IrType::Tensor { element, .. } => Some((lane_of_element(*element), IrType::Tensor {
            element: *element,
            shape: crate::types::TensorShape::static_rank(Vec::new()),
        })),
        _ => None,
    }
}

fn lane_of_scalar(scalar: &Scalar) -> Lane {
    match scalar {
        Scalar::F32 | Scalar::F64 => Lane::Float,
        _ => Lane::Int,
    }
}

fn lane_of_element(element: Element) -> Lane {
    match element {
        Element::F32 => Lane::Float,
        Element::I8 | Element::U8 | Element::I32 => Lane::Int,
        _ => Lane::Float,
    }
}

/// Decodes a constant payload into f64 lanes (the exact values the
/// interpreter computes for f32 lanes are the f32 rounding of these).
fn decode_f64(bytes: &[u8], lane: Lane) -> Option<Vec<f64>> {
    match lane {
        Lane::Float => {
            if bytes.len() % 4 != 0 {
                return None;
            }
            Some(
                bytes
                    .chunks_exact(4)
                    .map(|chunk| f64::from(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])))
                    .collect(),
            )
        }
        Lane::Int => {
            if bytes.len() % 4 != 0 {
                return None;
            }
            Some(
                bytes
                    .chunks_exact(4)
                    .map(|chunk| i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f64)
                    .collect(),
            )
        }
    }
}

/// Encodes f64 lanes back into a constant payload.
fn encode_f64(values: &[f64], lane: Lane) -> Vec<u8> {
    match lane {
        Lane::Float => values
            .iter()
            .flat_map(|value| (*value as f32).to_le_bytes())
            .collect(),
        Lane::Int => values
            .iter()
            .flat_map(|value| (*value as i32).to_le_bytes())
            .collect(),
    }
}

/// A fold the pass will apply.
#[derive(Debug, Clone)]
struct Fold {
    /// The function the folded op lives in.
    function: usize,
    /// The region path of the folded op.
    region: Vec<usize>,
    /// The op's position in its region.
    op: usize,
    /// The result type id of the folded op.
    type_id: u32,
    /// The fused constant's payload.
    bytes: Vec<u8>,
    /// Whether the fused value is a tensor.
    is_tensor: bool,
}

/// The constant-folding pass.
pub fn const_fold(module: &mut Module) -> Result<(), Vec<Diagnostic>> {
    let mut folds: Vec<Fold> = Vec::new();

    for (function_index, function) in module.functions.iter().enumerate() {
        let ordered = ordered_ops(function);
        let mut arena: Vec<Entry> = Vec::new();
        let mut used_consts = vec![false; module.consts.len()];
        // The ops as the interpreter sees them, flat.
        let flat: Vec<&OpInstance> = ordered
            .iter()
            .map(|(path, index)| {
                let mut region = &function.regions[path[0]];
                for step in &path[1..] {
                    region = &region.regions[*step];
                }
                &region.ops[*index]
            })
            .collect();

        for (position, (path, op_index)) in ordered.iter().enumerate() {
            let op = &flat[position];

            // A constant op claims the first unused constant of its type —
            // exactly as the interpreter's `take_const` does.
            if op.op_id.starts_with("const.") {
                if let Some(const_index) = module
                    .consts
                    .iter()
                    .position(|constant| constant.type_id == op.results[0] && !used_consts[constant.const_id as usize])
                {
                    used_consts[const_index] = true;
                    let lane = lane_of(module, op.results[0]).map(|(lane, _)| lane);
                    let value = match lane {
                        Some(lane) => Known::Constant { bytes: module.consts[const_index].bytes.clone(), lane },
                        None => Known::Unknown,
                    };
                    arena.push(Entry { type_id: op.results[0], value, uses: 0 });
                } else {
                    arena.push(Entry { type_id: op.results[0], value: Known::Unknown, uses: 0 });
                }
                continue;
            }

            // The operand slots resolve the way the interpreter resolves
            // them: the least-used, oldest matching value.
            let mut operand_values: Vec<Option<usize>> = Vec::with_capacity(op.operands.len());
            for &type_id in &op.operands {
                let mut best: Option<usize> = None;
                for index in 0..arena.len() {
                    if arena[index].type_id != type_id {
                        continue;
                    }
                    match best {
                        None => best = Some(index),
                        Some(current) => {
                            if arena[index].uses < arena[current].uses
                                || (arena[index].uses == arena[current].uses && index < current)
                            {
                                best = Some(index);
                            }
                        }
                    }
                }
                if let Some(index) = best {
                    arena[index].uses += 1;
                    operand_values.push(Some(index));
                } else {
                    operand_values.push(None);
                }
            }

            // The fold is allowed only when no later op reads either
            // operand's type: the rewrite removes the reads, and a later
            // reader would then resolve to a different value.
            let operand_types: Vec<u32> = op.operands.clone();
            let forbidden: Vec<u32> = operand_types.clone();
            let later_reader = flat[position + 1..].iter().any(|later| {
                later
                    .operands
                    .iter()
                    .any(|type_id| forbidden.contains(type_id))
            });

            let folded = if later_reader {
                None
            } else {
                fold_op(module, op, &operand_values, &arena)
            };

            match folded {
                Some((bytes, is_tensor)) => {
                    folds.push(Fold {
                        function: function_index,
                        region: path.clone(),
                        op: *op_index,
                        type_id: op.results[0],
                        bytes,
                        is_tensor,
                    });
                    arena.push(Entry { type_id: op.results[0], value: Known::Unknown, uses: 0 });
                }
                None => {
                    arena.push(Entry { type_id: op.results[0], value: Known::Unknown, uses: 0 });
                }
            }
        }
    }

    // Apply the folds: the op becomes the constant op, and the constant
    // joins the module's pool.
    for fold in &folds {
        let const_id = module.consts.len() as u32;
        module.consts.push(ConstantDecl {
            const_id,
            type_id: fold.type_id,
            bytes: fold.bytes.clone(),
        });
        let function = &mut module.functions[fold.function];
        let mut region = &mut function.regions[fold.region[0]];
        for step in &fold.region[1..] {
            region = &mut region.regions[*step];
        }
        let op = &mut region.ops[fold.op];
        op.op_id = if fold.is_tensor { "const.tensor".to_owned() } else { "const.scalar".to_owned() };
        op.operands = Vec::new();
    }

    Ok(())
}

/// Computes the folded value of an arithmetic op, when every operand is
/// a known constant of a compatible lane.
fn fold_op(
    module: &Module,
    op: &OpInstance,
    operand_values: &[Option<usize>],
    arena: &[Entry],
) -> Option<(Vec<u8>, bool)> {
    const ARITH2: &[&str] = &["arith.add", "arith.sub", "arith.mul", "arith.div", "arith.min", "arith.max"];
    const ARITH1: &[&str] = &["arith.neg", "arith.abs"];

    let is_tensor = matches!(module.types.get(op.results[0] as usize), Some(IrType::Tensor { .. }));
    let lane = match lane_of(module, op.results[0]) {
        Some((lane, _)) => lane,
        None => return None,
    };

    let values_of = |slot: usize| -> Option<Vec<f64>> {
        let index = operand_values.get(slot).copied().flatten()?;
        match &arena[index].value {
            Known::Constant { bytes, lane: value_lane } => {
                if *value_lane != lane {
                    return None;
                }
                decode_f64(bytes, lane)
            }
            Known::Unknown => None,
        }
    };

    if ARITH2.contains(&op.op_id.as_str()) && op.operands.len() == 2 {
        let left = values_of(0)?;
        let right = values_of(1)?;
        if left.len() != right.len() {
            return None;
        }
        let data: Vec<f64> = match op.op_id.as_str() {
            "arith.add" => left.iter().zip(&right).map(|(x, y)| x + y).collect(),
            "arith.sub" => left.iter().zip(&right).map(|(x, y)| x - y).collect(),
            "arith.mul" => left.iter().zip(&right).map(|(x, y)| x * y).collect(),
            "arith.div" => {
                if right.iter().any(|y| *y == 0.0) {
                    return None;
                }
                left.iter().zip(&right).map(|(x, y)| x / y).collect()
            }
            "arith.min" => left.iter().zip(&right).map(|(x, y)| x.min(*y)).collect(),
            "arith.max" => left.iter().zip(&right).map(|(x, y)| x.max(*y)).collect(),
            _ => return None,
        };
        if data.iter().any(|value| !value.is_finite()) {
            return None;
        }
        return Some((encode_f64(&data, lane), is_tensor));
    }

    if ARITH1.contains(&op.op_id.as_str()) && op.operands.len() == 1 {
        let values = values_of(0)?;
        let data: Vec<f64> = values
            .iter()
            .map(|value| match op.op_id.as_str() {
                "arith.neg" => -value,
                "arith.abs" => value.abs(),
                _ => *value,
            })
            .collect();
        if data.iter().any(|value| !value.is_finite()) {
            return None;
        }
        return Some((encode_f64(&data, lane), is_tensor));
    }

    None
}
