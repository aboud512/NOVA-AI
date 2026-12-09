//! `OP-CSE` — common subexpression elimination.
//!
//! Combines pairs of structurally identical pure ops — same catalogue
//! id, same operand type ids in order, same result type ids — into one
//! op. Effectful ops are never combined.
//!
//! # Correctness obligation (COMPILER_SPEC.md §5)
//!
//! Identical ops equivalent; effectful ops are never combined.
//!
//! # What this pass does not do
//!
//! It shares nothing about position, provenance or attributes (there are
//! none); two ops are interchangeable iff their **complete** value claim
//! is identical — id, operands, results. Output order follows the
//! document order; the surviving op is the first of each identical
//! class.

use nova_errors::Diagnostic;

use crate::module::{Module, OpInstance};
use nova_types::Effect;

/// An op is effect-free iff the catalogue says so — *and* the catalogue
/// entry and the effect are both parseable. An unknown opcode, or an
/// effect string the catalogue publishes but this parser does not know,
/// is **not** considered pure: such an op is never combined by this pass.
/// There is no default-to-pure fallback anywhere on this path.
fn is_pure(op: &OpInstance) -> bool {
    match crate::ops::lookup(&op.op_id) {
        Some(descriptor) => match Effect::parse(descriptor.effect) {
            Some(Effect::Pure) => true,
            _ => false,
        },
        None => false,
    }
}

/// A `const.*` op is never combinable: its operand identity is the
/// *position* in the consts table (the IR carries no SSA wiring), so two
/// `const.tensor` ops are never interchangeable — only the *same op*, at
/// the same operands and results, can combine.
fn is_combinable(op: &OpInstance) -> bool {
    is_pure(op) && !op.op_id.starts_with("const.")
}

/// The common-subexpression-elimination pass.
pub fn cse(module: &mut Module) -> Result<(), Vec<Diagnostic>> {
    for function in &mut module.functions {
        for region in &mut function.regions {
            let ops = std::mem::take(&mut region.ops);
            let mut seen: Vec<(OpInstance, usize)> = Vec::new();
            let mut duplicate = vec![false; ops.len()];
            for (index, op) in ops.iter().enumerate() {
                if !is_combinable(op) {
                    continue;
                }
                if let Some((_, _)) = seen.iter().find(|(first, _)| {
                    first.op_id == op.op_id
                        && first.operands == op.operands
                        && first.results == op.results
                }) {
                    duplicate[index] = true;
                } else {
                    seen.push((op.clone(), index));
                }
            }
            if duplicate.iter().any(|&flag| flag) {
                let kept: Vec<OpInstance> = ops
                    .into_iter()
                    .enumerate()
                    .filter(|(index, _)| !duplicate[*index])
                    .map(|(_, op)| op)
                    .collect();
                region.ops = kept;
            } else {
                region.ops = ops;
            }
        }
    }
    Ok(())
}
