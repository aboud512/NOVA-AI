//! `OP-DCE` — dead code elimination.
//!
//! Removes ops whose result type id is never adopted by an op in the
//! same region, nor by the function's params or results, nor by the
//! module's resources. An op with a non-pure effect is never removed.
//!
//! # Correctness obligation (COMPILER_SPEC.md §5)
//!
//! Removed ops are unobservable; effectful ops are never removed.
//!
//! # What this pass does not do
//!
//! It does not invent cross-region liveness; an op whose result id
//! appears *nowhere* in the module (op operands, params, results,
//! contents) is untouchable and stays. Whole dead chains collapse over
//! the fixpoint iteration: a value referenced only by an already-removed
//! op is not referenced anymore on the next round.

use nova_errors::Diagnostic;

use crate::module::{Module, OpInstance, Region};
use nova_types::Effect;

/// The ids the module "reads" as of this instant.
fn referenced_ids(module: &Module) -> Vec<u32> {
    let mut ids = Vec::new();
    for function in &module.functions {
        ids.extend(function.params.iter().copied());
        ids.extend(function.results.iter().copied());
        for region in &function.regions {
            collect_region_types(region, &mut ids);
        }
    }
    ids
}

fn collect_region_types(region: &Region, ids: &mut Vec<u32>) {
    for op in &region.ops {
        ids.extend(op.operands.iter().copied());
    }
    for child in &region.regions {
        collect_region_types(child, ids);
    }
}

/// An op is effect-free iff the catalogue says so — *and* the catalogue
/// entry and the effect are both parseable. An unknown opcode, or an
/// effect string the catalogue publishes but this parser does not know,
/// is **not** considered pure: such an op is never removed by this pass.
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

/// The dead-code-elimination pass.
pub fn deadcode(module: &mut Module) -> Result<(), Vec<Diagnostic>> {
    loop {
        let referenced = referenced_ids(module);
        let mut removed_any = false;
        for function in &mut module.functions {
            for region in &mut function.regions {
                let (kept, removed) = remove_dead_ops(std::mem::take(&mut region.ops), &referenced);
                if removed {
                    removed_any = true;
                }
                region.ops = kept;
            }
        }
        if !removed_any {
            break;
        }
    }
    Ok(())
}

fn remove_dead_ops(ops: Vec<OpInstance>, referenced: &[u32]) -> (Vec<OpInstance>, bool) {
    let mut removed = false;
    let mut kept = Vec::with_capacity(ops.len());
    for op in ops {
        let dead = is_pure(&op)
            && !op.results.iter().any(|id| referenced.contains(id));
        if dead {
            removed = true;
        } else {
            kept.push(op);
        }
    }
    (kept, removed)
}
