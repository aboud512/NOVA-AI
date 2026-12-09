//! `OP-SHAPE-SPEC` — shape specialisation.
//!
//! # Disabled by construction
//!
//! This pass is **registered but disabled**: `Module`'s type table is
//! always statically-ranked today (dynamically-ranked tensors are not
//! representable), so the rewrite the pass will perform — turning
//! dynamic-rank tensors into static ones — has nothing to do. The entry
//! point is kept so the pass is a first-class catalogue citizen with a
//! benchmark id and a written obligation; nothing it does changes a
//! byte.
//!
//! # Correctness obligation (COMPILER_SPEC.md §5)
//!
//! Shape metadata stays consistent with the type table. There is no such
//! observable difference because the module is unchanged.

use nova_errors::Diagnostic;

use crate::module::Module;

/// The pass — a no-op on the current module model.
pub fn shape_spec(module: &mut Module) -> Result<(), Vec<Diagnostic>> {
    let _ = module;
    Ok(())
}
