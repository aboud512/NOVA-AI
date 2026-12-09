//! The static validator of the IR module.
//!
//! The rules of `NOVA_IR_SPEC.md` §10, expressed over the in-memory model.
//! Every rejection carries a code published in `AGENT_ERROR_CODES.md`; no
//! code is invented, and every code the validator emits is listed in
//! [`VALIDATOR_CODES`].
//!
//! # The phases, in order
//!
//! Validation runs in a fixed order; the diagnostics are produced in the
//! same order every time for the same module. The phases:
//!
//! 1. **Schema versions** — all six mandatory versions present and the
//!    ones this reader implements, and the manifest binds to
//!    `nova.capabilities/1` (`NOVA1010` on a mismatch).
//! 2. **Type table** — every type id referenced anywhere resolves; no
//!    duplicate entries in the table (`NOVA5025`); referenced ids out of
//!    the table's range (`NOVA2029`); constant and function ids are unique
//!    and dense from zero (`NOVA5025`).
//! 3. **Catalogue** — every op id names a published operation
//!    (`NOVA5010`).
//! 4. **Signatures** — no implicit narrowing or integer↔float conversion
//!    (`NOVA2101`); operand elements equal where an operation requires it
//!    (`NOVA2104`); shapes broadcast-compatible, or inner dimensions
//!    equal (`NOVA2107`).
//! 5. **Regions** — a `control_region` or `train_loop` carries a static
//!    bound and a budget charge (`NOVA5012`); nesting never exceeds the
//!    cap (`NOVA5013`); a `data_source` never carries contents
//!    (`NOVA5002`).
//! 6. **Effects** — every op's required effect is declared by the
//!    enclosing function; every function's effect appears in the module
//!    manifest (`NOVA3003`).
//! 7. **Budget** — the module's total declared resource footprint does
//!    not exceed the manifest's budget; every non-safepoint region
//!    declares a `mem_bytes` charge (`NOVA5012`, `NOVA4021`).
//! 8. **Seeds** — any `rand.*` operation requires a seed resource
//!    (`NOVA5017`).
//! 9. **Externs** — every reference carries `sha256`, a non-empty hash and
//!    version, and a non-zero size (`NOVA5024`).
//! 10. **Preservation** — exactly one entry function exists and is named
//!     `"entry"` (`NOVA1006`); the manifest's minimum tier has a matching
//!     resource (`NOVA3002`); the binding schema is supported (already in
//!     phase 1).
//!
//! # Determinism
//!
//! The validator is a pure function of the module. No clock, no random
//! source, no iterators whose order is not defined, no hash-map iteration
//! on the output path. The diagnostics of a module are identical on every
//! run.

use std::collections::BTreeSet;

use nova_errors::Diagnostic;
use nova_types::{Effect, Tier};

use crate::module::{Module, Region};
use crate::ops::OPERATIONS;
use crate::regions::{MAX_REGION_NESTING, RegionKind};
use crate::types::{Dimension, Element, IrType, Scalar};
use crate::value::ResourceKind;

/// Every code this validator can produce.
///
/// The conformance suite asserts each of these against the registry.
pub const VALIDATOR_CODES: &[&str] = &[
    "NOVA1006", "NOVA1010", "NOVA2101", "NOVA2104", "NOVA2107", "NOVA2029", "NOVA3002",
    "NOVA3003", "NOVA4021", "NOVA5002", "NOVA5010", "NOVA5012", "NOVA5013", "NOVA5017",
    "NOVA5024", "NOVA5025",
];

/// Validates a module. The error is the full diagnostic set, in order.
pub fn validate(module: &Module) -> Result<(), Vec<Diagnostic>> {
    let mut diagnostics = Vec::new();
    check_schema_versions(module, &mut diagnostics);
    check_types(module, &mut diagnostics);
    check_catalogue(module, &mut diagnostics);
    check_signatures(module, &mut diagnostics);
    check_regions(module, &mut diagnostics);
    check_effects(module, &mut diagnostics);
    check_budget(module, &mut diagnostics);
    check_seeds(module, &mut diagnostics);
    check_externs(module, &mut diagnostics);
    check_preservation(module, &mut diagnostics);
    if diagnostics.is_empty() {
        Ok(())
    } else {
        Err(diagnostics)
    }
}

fn diag(code: &str, path: impl Into<String>, message: impl Into<String>) -> Diagnostic {
    Diagnostic::new(code, message).with_path(path.into())
}

fn scale_compatible(left: &[Dimension], right: &[Dimension]) -> bool {
    if left.len() != right.len() {
        return false;
    }
    left.iter().zip(right).all(|(a, b)| match (a, b) {
        (Dimension::Concrete(x), Dimension::Concrete(y)) => x == y || *x == 1 || *y == 1,
        (Dimension::Symbolic(x), Dimension::Symbolic(y)) => x == y,
        (Dimension::Concrete(1), Dimension::Symbolic(_))
        | (Dimension::Symbolic(_), Dimension::Concrete(1)) => true,
        _ => false,
    })
}

// ---------------------------------------------------------- phases 1–3

fn check_schema_versions(module: &Module, diagnostics: &mut Vec<Diagnostic>) {
    let versions = &module.schema_versions;
    let supported = [
        ("ir_schema_version", versions.ir_schema_version.as_str(), "1.0"),
        ("request_schema_version", versions.request_schema_version.as_str(), "1.0"),
        ("type_system_version", versions.type_system_version.as_str(), "1.0"),
        ("effect_set_version", versions.effect_set_version.as_str(), "1.0"),
        (
            "resource_descriptor_version",
            versions.resource_descriptor_version.as_str(),
            "1.0",
        ),
        ("codegen_abi_version", versions.codegen_abi_version.as_str(), "0"),
    ];
    for (name, found, expected) in supported {
        if found.is_empty() {
            diagnostics.push(diag(
                "NOVA1010",
                format!("schema_versions.{name}"),
                format!("the module does not declare `{name}`"),
            ));
        } else if found != expected {
            diagnostics.push(diag(
                "NOVA1010",
                format!("schema_versions.{name}"),
                format!("the module declares `{name}` = `{found}`; this reader implements `{expected}`"),
            ));
        }
    }
    if module.capabilities.binds_to != crate::module::CAPABILITIES_SCHEMA_ID {
        diagnostics.push(diag(
            "NOVA1010",
            "capabilities.binds_to",
            format!(
                "the module binds to `{}`; this reader implements `{}`",
                module.capabilities.binds_to,
                crate::module::CAPABILITIES_SCHEMA_ID
            ),
        ));
    }
}

fn check_types(module: &Module, diagnostics: &mut Vec<Diagnostic>) {
    // Duplicate type entries are never allowed.
    let mut seen = BTreeSet::new();
    for (index, ty) in module.types.iter().enumerate() {
        if !seen.insert(ty) {
            diagnostics.push(diag(
                "NOVA5025",
                format!("types[{index}]"),
                "the type table contains the same type twice",
            ));
        }
    }

    // Every referenced id resolves.
    let mut ids = Vec::new();
    for constant in &module.consts {
        ids.push((constant.type_id, format!("consts[{}].type_id", constant.const_id)));
    }
    for function in &module.functions {
        for &id in &function.params {
            ids.push((id, format!("functions[{}].params", function.func_id)));
        }
        for &id in &function.results {
            ids.push((id, format!("functions[{}].results", function.func_id)));
        }
        for region in &function.regions {
            collect_region_type_ids(region, &mut ids);
        }
    }
    for (id, path) in ids {
        if (id as usize) >= module.types.len() {
            diagnostics.push(diag(
                "NOVA2029",
                path,
                format!("type id {id} is referenced but absent from the module's type table"),
            ));
        }
    }

    // Constant ids unique and dense.
    let mut const_ids = BTreeSet::new();
    for constant in &module.consts {
        if !const_ids.insert(constant.const_id) {
            diagnostics.push(diag(
                "NOVA5025",
                "consts",
                format!("constant id {} is declared more than once", constant.const_id),
            ));
        }
    }
    for (index, id) in const_ids.iter().enumerate() {
        if *id != index as u32 {
            diagnostics.push(diag(
                "NOVA5025",
                "consts",
                format!("constant id {id} is not dense from zero"),
            ));
            break;
        }
    }

    // Function ids dense from zero.
    for (index, function) in module.functions.iter().enumerate() {
        if function.func_id as usize != index {
            diagnostics.push(diag(
                "NOVA5025",
                format!("functions[{index}].func_id"),
                format!("function at index {index} carries func_id {}", function.func_id),
            ));
        }
    }

    // Function names unique.
    let mut names = BTreeSet::new();
    for (index, function) in module.functions.iter().enumerate() {
        if !names.insert(&function.name) {
            diagnostics.push(diag(
                "NOVA5025",
                format!("functions[{index}].name"),
                format!("the function name `{}` is declared more than once", function.name),
            ));
        }
    }
}

fn collect_region_type_ids(region: &Region, ids: &mut Vec<(u32, String)>) {
    for op in &region.ops {
        for &id in &op.operands {
            ids.push((id, "<operand>".to_owned()));
        }
        for &id in &op.results {
            ids.push((id, "<result>".to_owned()));
        }
    }
    for nested in &region.regions {
        collect_region_type_ids(nested, ids);
    }
}

fn check_catalogue(module: &Module, diagnostics: &mut Vec<Diagnostic>) {
    let in_catalogue: BTreeSet<&str> = OPERATIONS.iter().map(|op| op.id).collect();
    for function in &module.functions {
        for region in &function.regions {
            for op in &region.ops {
                if !in_catalogue.contains(op.op_id.as_str()) {
                    diagnostics.push(diag(
                        "NOVA5010",
                        format!("functions[{}].ops[{}.{}]", function.func_id, region.kind.as_str(), op.op_id),
                        format!("`{}` is not in the published operation catalogue", op.op_id),
                    ));
                }
            }
        }
    }
}

// -------------------------------------------------------- phase 4: ops

fn check_signatures(module: &Module, diagnostics: &mut Vec<Diagnostic>) {
    for function in &module.functions {
        check_ops_in_region(module, &function.regions, diagnostics);
    }
}

fn check_ops_in_region(
    module: &Module,
    regions: &[Region],
    diagnostics: &mut Vec<Diagnostic>,
) {
    for region in regions {
        for op in &region.ops {
            check_op_signature(module, region, op, diagnostics);
        }
        check_ops_in_region(module, &region.regions, diagnostics);
    }
}

fn is_float_element(element: Element) -> bool {
    matches!(element, Element::F16 | Element::Bf16 | Element::F32 | Element::F64)
}

fn check_op_signature(
    module: &Module,
    _region: &Region,
    op: &crate::module::OpInstance,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let operands: Vec<&IrType> = op
        .operands
        .iter()
        .filter_map(|&id| module.types.get(id as usize))
        .collect();
    let results: Vec<&IrType> = op
        .results
        .iter()
        .filter_map(|&id| module.types.get(id as usize))
        .collect();
    if operands.len() != op.operands.len() || results.len() != op.results.len() {
        // An unresolvable reference was diagnosed in the type-table phase;
        // the op's own signature cannot be checked meaningfully.
        return;
    }
    let path = format!("op[{}]", op.op_id);

    // The integer↔float boundary is never crossed implicitly. Report it
    // at most once per operation, at the first crossing.
    if !op.op_id.starts_with("cast.") {
        'outer: for operand in &operands {
            for result in &results {
                if crosses_int_float(operand, result) {
                    diagnostics.push(diag(
                        "NOVA2101",
                        &path,
                        "a float and an integer type differ on this operand; an explicit cast is required",
                    ));
                    break 'outer;
                }
            }
        }
    }

    let in_tensor = |index: usize| -> Option<(Element, &[Dimension])> {
        operands.get(index).and_then(|ty| match ty {
            IrType::Tensor { element, shape } => Some((*element, &shape.dims[..])),
            _ => None,
        })
    };
    let out_tensor = |index: usize| -> Option<(Element, &[Dimension])> {
        results.get(index).and_then(|ty| match ty {
            IrType::Tensor { element, shape } => Some((*element, &shape.dims[..])),
            _ => None,
        })
    };
    let elementwise_ops = [
        "arith.add", "arith.sub", "arith.mul", "arith.div", "arith.min", "arith.max",
        "cmp.eq", "cmp.ne", "cmp.lt", "cmp.le", "cmp.gt", "cmp.ge",
    ];
    if elementwise_ops.contains(&op.op_id.as_str()) {
        if operands.len() != 2 || results.len() != 1 {
            diagnostics.push(diag(
                "NOVA2104",
                &path,
                format!("`{}` takes exactly two operands and produces one result", op.op_id),
            ));
            return;
        }
        let Some((left_el, left_dims)) = in_tensor(0) else {
            diagnostics.push(diag("NOVA2104", &path, "the operand must be a tensor"));
            return;
        };
        let Some((right_el, right_dims)) = in_tensor(1) else {
            diagnostics.push(diag("NOVA2104", &path, "the operand must be a tensor"));
            return;
        };
        if left_el != right_el {
            diagnostics.push(diag(
                "NOVA2104",
                &path,
                format!(
                    "the operands of `{}` have storage element types `{}` and `{}`",
                    op.op_id,
                    left_el.as_str(),
                    right_el.as_str()
                ),
            ));
        }
        if !scale_compatible(left_dims, right_dims) {
            diagnostics.push(diag(
                "NOVA2107",
                &path,
                format!("the operand shapes of `{}` cannot be broadcast together", op.op_id),
            ));
        }
        if let Some((_, result_dims)) = out_tensor(0) {
            if result_dims.len() != left_dims.len().max(right_dims.len()) {
                diagnostics.push(diag(
                    "NOVA2107",
                    &path,
                    format!("the result rank of `{}` must be the broadcast rank", op.op_id),
                ));
            }
        }
        return;
    }

    if op.op_id == "select.cond" {
        if operands.len() != 3 || results.len() != 1 {
            diagnostics.push(diag("NOVA2104", &path, "select.cond takes three operands and one result"));
            return;
        }
        let dims: Vec<&[Dimension]> = operands
            .iter()
            .filter_map(|ty| match ty {
                IrType::Tensor { shape, .. } => Some(&shape.dims[..]),
                _ => None,
            })
            .collect();
        if dims.len() != 3 {
            diagnostics.push(diag("NOVA2104", &path, "select.cond operands must be tensors"));
            return;
        }
        if !scale_compatible(dims[0], dims[1]) || !scale_compatible(dims[0], dims[2]) {
            diagnostics.push(diag(
                "NOVA2107",
                &path,
                "the condition and the values cannot be broadcast together",
            ));
        }
        return;
    }

    if matches!(
        op.op_id.as_str(),
        "norm.rms" | "norm.layer" | "norm.batch" | "act.relu" | "act.gelu" | "act.silu"
            | "act.swiglu" | "act.sigmoid" | "act.tanh" | "act.softmax"
    ) {
        if operands.len() != 1 || results.len() != 1 {
            diagnostics.push(diag("NOVA2104", &path, "this op takes one operand and one result"));
            return;
        }
        let Some((in_el, in_dims)) = in_tensor(0) else {
            diagnostics.push(diag("NOVA2104", &path, "the operand must be a tensor"));
            return;
        };
        let Some((out_el, out_dims)) = out_tensor(0) else {
            diagnostics.push(diag("NOVA2104", &path, "the result must be a tensor"));
            return;
        };
        if out_el != in_el {
            diagnostics.push(diag("NOVA2107", &path, "the result element must equal the operand element"));
        }
        if out_dims != in_dims {
            diagnostics.push(diag("NOVA2107", &path, "the result shape must equal the operand shape"));
        }
        return;
    }

    if op.op_id == "matmul.gemm" {
        if operands.len() != 2 || results.len() != 1 {
            diagnostics.push(diag("NOVA2104", &path, "gemm takes two operands and one result"));
            return;
        }
        let (_, left) = match in_tensor(0) {
            Some(parts) => (parts.0, parts.1),
            None => {
                diagnostics.push(diag("NOVA2104", &path, "the first gemm operand must be a tensor"));
                return;
            }
        };
        let (_, right) = match in_tensor(1) {
            Some(parts) => (parts.0, parts.1),
            None => {
                diagnostics.push(diag("NOVA2104", &path, "the second gemm operand must be a tensor"));
                return;
            }
        };
        if left.len() != 2 || right.len() != 2 {
            diagnostics.push(diag("NOVA2107", &path, "gemm operands must be rank 2"));
            return;
        }
        if left[1] != right[0] {
            diagnostics.push(diag(
                "NOVA2107",
                &path,
                "gemm requires the inner dimensions to agree",
            ));
        }
        if let Some((out_el, out_dims)) = out_tensor(0) {
            if out_dims.len() != 2 || out_dims[0] != left[0] || out_dims[1] != right[1] {
                diagnostics.push(diag(
                    "NOVA2107",
                    &path,
                    "the gemm result must have shape (m, n)",
                ));
            }
            let _ = out_el;
        }
        return;
    }

    if op.op_id == "cast.to_f32" || op.op_id == "cast.to_i32" {
        let wanted = if op.op_id == "cast.to_f32" { Element::F32 } else { Element::I32 };
        if let Some((out_el, _)) = out_tensor(0) {
            if out_el != wanted {
                diagnostics.push(diag(
                    "NOVA2107",
                    &path,
                    format!("`{}` produces storage element `{}`", op.op_id, wanted.as_str()),
                ));
            }
        }
        return;
    }

    if op.op_id == "quant.quantize" || op.op_id == "quant.dequantize" {
        if operands.len() != 1 || results.len() != 1 {
            diagnostics.push(diag("NOVA2104", &path, "quant ops take one operand and one result"));
        }
        return;
    }

    if op.op_id.starts_with("rand.") {
        // rand ops produce a tensor; shape is not checked (it comes from
        // the region's own params, which are not modelled here).
        if results.len() != 1 || !results[0].is_tensor() {
            diagnostics.push(diag("NOVA2104", &path, "rand ops produce a single tensor"));
        }
        return;
    }

    if op.op_id.starts_with("mem.") || op.op_id.starts_with("resource.") || op.op_id.starts_with("ctl.") {
        // Memory, resource and control ops: kinds not checked here — the
        // catalogue carries their metadata; their semantics are not part of
        // this validator.
        return;
    }

    if op.op_id == "model.forward" || op.op_id == "model.layer_stats" {
        if operands.len() != 2 || results.len() != 1 {
            diagnostics.push(diag("NOVA2104", &path, "model ops take (model, tensor) and produce a tensor"));
            return;
        }
        match &operands[0] {
            IrType::Model => {}
            _ => diagnostics.push(diag("NOVA2104", &path, "the first operand must be a model handle")),
        }
        if !operands[1].is_tensor() {
            diagnostics.push(diag("NOVA2104", &path, "the second operand must be a tensor"));
        }
        return;
    }
}

fn crosses_int_float(a: &IrType, b: &IrType) -> bool {
    fn int_element(e: Element) -> bool {
        matches!(e, Element::I8 | Element::U8 | Element::I32)
    }
    fn float_element(e: Element) -> bool {
        is_float_element(e)
    }
    match (a, b) {
        (IrType::Tensor { element: a, .. }, IrType::Tensor { element: b, .. }) => {
            int_element(*a) && float_element(*b) || float_element(*a) && int_element(*b)
        }
        (IrType::Scalar(a), IrType::Scalar(b)) => {
            a.is_integer() != b.is_integer() && (is_float_scalar(a) || is_float_scalar(b))
        }
        _ => false,
    }
}

fn is_float_scalar(scalar: &Scalar) -> bool {
    matches!(scalar, Scalar::F32 | Scalar::F64)
}

// -------------------------------------------------------- phase 5: regions

fn check_regions(module: &Module, diagnostics: &mut Vec<Diagnostic>) {
    // Depth-bounded traversal with an explicit stack keeps the borrow
    // structure simple and allocation-free in the common case.
    for function in &module.functions {
        for region in &function.regions {
            check_region_tree(region, 1, diagnostics);
        }
    }
}

fn check_region_tree(region: &Region, depth: usize, diagnostics: &mut Vec<Diagnostic>) {
    if depth > MAX_REGION_NESTING as usize {
        diagnostics.push(diag(
            "NOVA5013",
            format!("region[{}]", region.kind.as_str()),
            format!("region nesting exceeds the published cap of {MAX_REGION_NESTING}"),
        ));
    }
    match region.kind {
        RegionKind::Safepoint => {}
        RegionKind::TensorGraph
        | RegionKind::DataSource
        | RegionKind::Orchestration
        | RegionKind::TrainLoop
        | RegionKind::ControlRegion => {
            if region.budget.mem_bytes.is_none() {
                diagnostics.push(diag(
                    "NOVA5012",
                    format!("region[{}].budget.mem_bytes", region.kind.as_str()),
                    "this region must declare a memory budget charge",
                ));
            }
        }
    }
    match region.kind {
        RegionKind::ControlRegion | RegionKind::TrainLoop => {
            match region.bound {
                // A static bound must be a positive integer; zero and
                // absent are both rejected with `NOVA5012` (the project
                // lead's ruling of 2026-11-13: `Some(n)` with `n > 0`).
                Some(bound) if bound > 0 => {}
                Some(_) => diagnostics.push(diag(
                    "NOVA5012",
                    format!("region[{}].bound", region.kind.as_str()),
                    "the bound must be a positive static integer",
                )),
                None => diagnostics.push(diag(
                    "NOVA5012",
                    format!("region[{}].bound", region.kind.as_str()),
                    "this region must carry a static bound",
                )),
            }
        }
        _ => {}
    }
    if region.kind == RegionKind::DataSource && region.contents.is_some() {
        diagnostics.push(diag(
            "NOVA5002",
            "data_source.contents",
            "a data source is a specification; it must not carry the dataset's contents",
        ));
    }
    for nested in &region.regions {
        check_region_tree(nested, depth + 1, diagnostics);
    }
}

// -------------------------------------------------------- phase 6: effects

fn check_effects(module: &Module, diagnostics: &mut Vec<Diagnostic>) {
    // Union of every function's effects must appear in the manifest.
    let mut union: BTreeSet<Effect> = BTreeSet::new();
    for function in &module.functions {
        union.extend(function.effects.iter().copied());
    }
    for effect in &union {
        if !module.capabilities.effects.contains(effect) {
            diagnostics.push(diag(
                "NOVA3003",
                "capabilities.effects",
                format!(
                    "the module performs the effect `{}`, which the manifest does not declare",
                    effect.as_str()
                ),
            ));
        }
    }
    // Every op's required effect must be declared by the enclosing function.
    let effect_of: BTreeSet<&str> = OPERATIONS.iter().map(|op| op.effect).collect();
    for function in &module.functions {
        for region in &function.regions {
            check_region_effects(region, &function.effects, &effect_of, diagnostics);
        }
    }
}

fn check_region_effects(
    region: &Region,
    declared: &BTreeSet<Effect>,
    _known: &BTreeSet<&str>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    for op in &region.ops {
        let expected = OPERATIONS
            .iter()
            .find(|candidate| candidate.id == op.op_id)
            .map(|candidate| candidate.effect);
        if let Some(effect) = expected {
            let effect = Effect::parse(effect).expect("the registry carries published effects");
            if !declared.contains(&effect) {
                diagnostics.push(diag(
                    "NOVA3003",
                    format!("op[{}]", op.op_id),
                    format!(
                        "operation `{}` requires the effect `{}`, which the enclosing function does not declare",
                        op.op_id, effect.as_str()
                    ),
                ));
            }
        }
    }
    for nested in &region.regions {
        check_region_effects(nested, declared, _known, diagnostics);
    }
}

// -------------------------------------------------------- phase 7: budget

fn check_budget(module: &Module, diagnostics: &mut Vec<Diagnostic>) {
    let total: u64 = module.resources.iter().map(|resource| resource.mem_bytes).sum();
    if total > module.capabilities.budget_mem_bytes {
        diagnostics.push(diag(
            "NOVA4021",
            "resources",
            format!(
                "the declared resources charge {total} bytes, exceeding the module budget of {} bytes",
                module.capabilities.budget_mem_bytes
            ),
        ));
    }
}

// -------------------------------------------------------- phase 8: seeds

fn check_seeds(module: &Module, diagnostics: &mut Vec<Diagnostic>) {
    let has_seed = module
        .resources
        .iter()
        .any(|resource| resource.kind == ResourceKind::Seed && resource.seed.is_some());
    let needs_seed = module.functions.iter().any(|function| {
        function.regions.iter().any(|region| region_uses_rand(region))
    });
    if needs_seed && !has_seed {
        diagnostics.push(diag(
            "NOVA5017",
            "resources",
            "a rand.* operation requires a seed resource of kind `seed` with a declared value",
        ));
    }
}

fn region_uses_rand(region: &Region) -> bool {
    region
        .ops
        .iter()
        .any(|op| op.op_id.starts_with("rand."))
        || region.regions.iter().any(region_uses_rand)
}

// ------------------------------------------------------- phase 9: externs

fn check_externs(module: &Module, diagnostics: &mut Vec<Diagnostic>) {
    for extern_ref in &module.externs {
        let path = format!("externs[{}]", extern_ref.artefact_id);
        if extern_ref.hash_alg != "sha256" {
            diagnostics.push(diag(
                "NOVA5024",
                format!("{path}.hash_alg"),
                format!(
                    "the hash algorithm `{}` is not supported; only `sha256` is published",
                    extern_ref.hash_alg
                ),
            ));
        }
        if extern_ref.hash.is_empty() {
            diagnostics.push(diag(
                "NOVA5024",
                format!("{path}.hash"),
                "the artefact reference carries no digest",
            ));
        }
        if extern_ref.version.is_empty() {
            diagnostics.push(diag(
                "NOVA5024",
                format!("{path}.version"),
                "the artefact reference carries no version",
            ));
        }
        if extern_ref.size_bytes == 0 {
            diagnostics.push(diag(
                "NOVA5024",
                format!("{path}.size_bytes"),
                "the artefact reference carries a zero size",
            ));
        }
    }
}

// ------------------------------------------------- phase 10: preservation

fn check_preservation(module: &Module, diagnostics: &mut Vec<Diagnostic>) {
    let entries: Vec<&crate::module::Function> = module
        .functions
        .iter()
        .filter(|function| function.name == "entry")
        .collect();
    if entries.is_empty() {
        diagnostics.push(diag(
            "NOVA1006",
            "functions",
            "the module carries no entry function named `entry`",
        ));
    } else if entries.len() > 1 {
        diagnostics.push(diag(
            "NOVA1006",
            "functions",
            "the module carries more than one function named `entry`",
        ));
    }

    // Hardware requirement satisfiable by resources.
    let requirement = module.capabilities.hardware_min_tier;
    if requirement.rank() > Tier::Scalar.rank() {
        let supported = module
            .resources
            .iter()
            .any(|resource| {
                resource
                    .hardware
                    .map(|tier| tier.rank() >= requirement.rank())
                    .unwrap_or(false)
            });
        if !supported {
            diagnostics.push(diag(
                "NOVA3002",
                "resources",
                format!(
                    "the module requires minimum tier `{}`, but no resource declares support for it",
                    requirement.as_str()
                ),
            ));
        }
    }
}
