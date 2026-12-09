//! The IR builder core (Phase 3, unit P3-W1) — `build_graph`.
//!
//! Compiles a **validated** `build_graph` request into a validated
//! [`Module`]. Nothing the validator already decided is re-decided here;
//! the builder re-reads only what the request *declares* and lowers it
//! faithfully, or refuses with a registered code and the request's own
//! diagnostics left untouched.
//!
//! # What the builder does
//!
//! * produces the `entry` function with one `tensor_graph` region, whose
//!   ops are the graph's nodes in document order;
//! * builds the type table dense from zero (inputs, then node outputs, in
//!   document order), with structural deduplication of identical types;
//! * declares the function's effect set as the union of the catalogue
//!   effects of the graph's ops, and the module's manifest likewise;
//! * carries the request's resource envelope into the region budget and
//!   the module's memory budget, plus a `scratch` arena resource; a
//!   `compute-tier` resource appears only when the request declares a
//!   minimum tier above `Scalar`, and a `seed` resource only when the
//!   graph uses a `rand.*` op;
//! * records provenance in `debug` — one record per op, naming
//!   `payload.graph.nodes[i].op`, exactly the path the plan names;
//! * validates the built module before returning it. On failure the
//!   diagnostics are returned unchanged.
//!
//! # What the builder does not do
//!
//! * no optimisation passes, no legalisation, no kernels, no engines;
//! * no other intent — `build_graph` only (other intents are refused with
//!   `NOVA5010`, the registered "not implemented by this layer" code this
//!   project already uses for that situation in `nova-vm`);
//! * no `.nir` file is created or written anywhere;
//! * `const.tensor` nodes may carry `attrs.values`, a JSON array of
//!   number literals; a node with that attribute lowers to an
//!   `const.tensor` op whose payload is the little-endian `f32` encoding
//!   of the values. Every other attribute of every other op is unread;
//! * no shapes it cannot read from the document.

use std::collections::BTreeSet;

use nova_canonical::Value;
use nova_errors::Diagnostic;
use nova_request::{Intent, Request};
use nova_validate::IrPlan;

use crate::module::{
    BudgetCharge, Capabilities, DebugInfo, Function, Lifetime, Module, ModuleMeta, OpInstance,
    OpProvenance, Ownership, Region, ResourceDecl, SchemaVersions, CAPABILITIES_SCHEMA_ID,
};
use crate::module::SCHEMA_VERSION;
use crate::ops::lookup;
use crate::regions::RegionKind;
use crate::types::{Dimension, Element, IrType, ShapeSymbol};
use crate::validate::validate;
use crate::value::ResourceKind;
use nova_types::{Effect, Tier};

fn diag(code: &str, path: impl Into<String>, message: impl Into<String>) -> Diagnostic {
    Diagnostic::new(code, message).with_path(path.into())
}

#[derive(Debug, Clone)]
struct GraphInput {
    id: String,
    ty: Option<IrType>,
}

#[derive(Debug, Clone)]
struct GraphNode {
    op: String,
    inputs: Vec<String>,
    out: Option<(String, IrType)>,
    attrs: nova_canonical::Object,
}

fn parse_graph(request: &Request) -> Result<(Vec<GraphInput>, Vec<GraphNode>, Vec<String>), Vec<Diagnostic>> {
    let mut diagnostics = Vec::new();

    let graph = match request.payload.get("graph") {
        Some(Value::Object(graph)) => graph,
        Some(_) => {
            return Err(vec![diag(
                "NOVA2001",
                "payload.graph",
                "the `graph` field must be an object",
            )])
        }
        None => {
            return Err(vec![diag(
                "NOVA1006",
                "payload.graph",
                "the graph is missing the `graph` field",
            )])
        }
    };

    let parse_tensor = |object: &nova_canonical::Object, _path: &str| -> Option<IrType> {
        // kind: "tensor" | "buffer"; both validated upstream, read again.
        let kind = object.get("kind").and_then(Value::as_str).unwrap_or("tensor");
        let element_name = object.get("element").and_then(Value::as_str);
        let element = element_name.and_then(|name| Element::ALL.iter().find(|e| e.as_str() == name).copied());
        let dims: Option<Vec<Dimension>> = match object.get("shape") {
            Some(Value::Array(entries)) => {
                let mut dims = Vec::with_capacity(entries.len());
                for entry in entries.iter() {
                    match entry {
                        Value::Int(extent) => {
                            if *extent < 0 {
                                return None;
                            }
                            dims.push(Dimension::Concrete(*extent as u64))
                        }
                        Value::Str(symbol) => match ShapeSymbol::ALL
                            .iter()
                            .find(|s| s.as_str() == symbol)
                        {
                            Some(symbol) => dims.push(Dimension::Symbolic(*symbol)),
                            None => return None,
                        },
                        _ => return None,
                    }
                }
                Some(dims)
            }
            None => None,
            Some(_) => return None,
        };
        match (kind, element, dims) {
            ("buffer", Some(element), _) => Some(IrType::Buffer { element }),
            ("tensor", Some(element), Some(dims)) => Some(IrType::tensor(element, dims)),
            ("tensor", Some(element), None) => Some(IrType::dynamic_tensor(element)),
            _ => None,
        }
    };

    let mut inputs: Vec<GraphInput> = Vec::new();
    match graph.get("inputs") {
        Some(Value::Array(entries)) => {
            for (index, entry) in entries.iter().enumerate() {
                let path = format!("payload.graph.inputs[{index}]");
                let id = entry.get("id").and_then(Value::as_str).unwrap_or("").to_owned();
                let ty = entry.get("type").and_then(Value::as_object).and_then(|o| parse_tensor(o, &path));
                if id.is_empty() || ty.is_none() {
                    diagnostics.push(diag(
                        "NOVA1006",
                        format!("{path}"),
                        "an input needs a non-empty `id` and a tensor/buffer `type`",
                    ));
                }
                inputs.push(GraphInput { id, ty });
            }
        }
        Some(_) => {
            diagnostics.push(diag("NOVA2001", "payload.graph.inputs", "the `inputs` field must be an array"));
        }
        None => {
            diagnostics.push(diag("NOVA1006", "payload.graph.inputs", "the graph is missing the `inputs` field"));
        }
    }

    let mut nodes: Vec<GraphNode> = Vec::new();
    match graph.get("nodes") {
        Some(Value::Array(entries)) => {
            for (index, entry) in entries.iter().enumerate() {
                let path = format!("payload.graph.nodes[{index}]");
                let id = entry.get("id").and_then(Value::as_str).unwrap_or("").to_owned();
                let op = entry.get("op").and_then(Value::as_str).unwrap_or("").to_owned();
                let operands = match entry.get("inputs") {
                    Some(Value::Array(list)) => list
                        .iter()
                        .filter_map(Value::as_str)
                        .map(str::to_owned)
                        .collect(),
                    _ => Vec::new(),
                };
                let out = entry.get("out").and_then(Value::as_object).and_then(|o| {
                    let out_id = o.get("id").and_then(Value::as_str).unwrap_or("").to_owned();
                    let out_type = o.get("type").and_then(Value::as_object).and_then(|t| parse_tensor(t, &path));
                    out_type.map(|ty| (out_id, ty))
                });
                let attrs = entry.get("attrs").and_then(Value::as_object).cloned().unwrap_or_default();
                if id.is_empty() || op.is_empty() {
                    diagnostics.push(diag("NOVA1006", format!("{path}"), "a node needs a non-empty `id` and `op`"));
                }
                nodes.push(GraphNode { op, inputs: operands, out, attrs });
            }
        }
        Some(_) => diagnostics.push(diag("NOVA2001", "payload.graph.nodes", "the `nodes` field must be an array")),
        None => diagnostics.push(diag("NOVA1006", "payload.graph.nodes", "the graph is missing the `nodes` field")),
    }

    let outputs: Vec<String> = match graph.get("outputs") {
        Some(Value::Array(entries)) => entries
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect(),
        Some(_) => {
            diagnostics.push(diag("NOVA2001", "payload.graph.outputs", "the `outputs` field must be an array"));
            Vec::new()
        }
        None => {
            diagnostics.push(diag("NOVA1006", "payload.graph.outputs", "the graph is missing the `outputs` field"));
            Vec::new()
        }
    };

    if diagnostics.is_empty() {
        Ok((inputs, nodes, outputs))
    } else {
        Err(diagnostics)
    }
}

/// Builds the type table: every declared tensor/buffer type, deduplicated
/// structurally, ids dense from zero. Returns the table and the map
/// `producer id -> (position in acquisition order) -> type id`.
fn build_type_table(
    inputs: &[GraphInput],
    nodes: &[GraphNode],
) -> (Vec<IrType>, Vec<(String, u32)>) {
    let mut types: Vec<IrType> = Vec::new();
    let mut id_of: Vec<(String, u32)> = Vec::new();

    let mut push_type = |ty: IrType| -> u32 {
        if let Some(index) = types.iter().position(|existing| *existing == ty) {
            return index as u32;
        }
        types.push(ty);
        (types.len() - 1) as u32
    };

    for input in inputs {
        if let Some(ty) = &input.ty {
            let type_id = push_type(ty.clone());
            id_of.push((input.id.clone(), type_id));
        }
    }

    for node in nodes {
        if let Some((out_id, ty)) = &node.out {
            let type_id = push_type(ty.clone());
            id_of.push((out_id.clone(), type_id));
        }
    }

    (types, id_of)
}

fn type_id_of(id_of: &[(String, u32)], name: &str) -> Option<u32> {
    id_of.iter().find(|(id, _)| id == name).map(|&(_, type_id)| type_id)
}

fn build_region_ops(
    nodes: &[GraphNode],
    id_of: &[(String, u32)],
    module_effects: &mut BTreeSet<Effect>,
) -> Result<Vec<OpInstance>, Vec<Diagnostic>> {
    let mut ops = Vec::with_capacity(nodes.len());

    for (index, node) in nodes.iter().enumerate() {
        let op_path = format!("payload.graph.nodes[{index}]");
        let descriptor = lookup(&node.op).ok_or_else(|| {
            vec![diag(
                "NOVA5010",
                op_path.clone(),
                format!("the operation `{}` is not in the published catalogue", node.op),
            )]
        })?;

        let effect = Effect::parse(descriptor.effect)
            .expect("the registry carries published effects");
        module_effects.insert(effect);

        // Operands: resolve each input id to its producer's type id.
        let mut operands = Vec::with_capacity(node.inputs.len());
        for (slot, input_id) in node.inputs.iter().enumerate() {
            match type_id_of(id_of, input_id) {
                Some(type_id) => operands.push(type_id),
                None => {
                    return Err(vec![diag(
                        "NOVA1006",
                        format!("{op_path}.inputs[{slot}]"),
                        format!("the value `{input_id}` is produced by no input and no node"),
                    )])
                }
            }
        }

        // Result: a node must declare an `out.type` — the builder does not
        // invent shapes (the schema permits a missing `out.type`, the IR
        // cannot lower one without knowing the result type).
        let Some((_, _)) = &node.out else {
            return Err(vec![diag(
                "NOVA1006",
                format!("{op_path}.out"),
                "a node without a declared `out.type` cannot be lowered; the builder does not infer shapes",
            )]);
        };
        // id_of keys on the declared out id of the node.
        let Some(out_type_id) = node.out.as_ref().and_then(|(out_id, _)| type_id_of(id_of, out_id)) else {
            return Err(vec![diag(
                "NOVA1006",
                format!("{op_path}.out.type"),
                "the node's declared output type id cannot be resolved",
            )]);
        };

        ops.push(OpInstance {
            op_id: node.op.clone(),
            operands,
            results: vec![out_type_id],
        });
    }

    Ok(ops)
}

/// Builds the constants from `const.tensor` nodes carrying
/// `attrs.values`, in node order. Constants are consumed by the
/// interpreter in declaration order per type id, so the declaration
/// order here is the interpreter's consumption order.
///
/// A `const.tensor` node without `attrs.values` lowers with no payload
/// and fails execution exactly as before; a node that carries the
/// attribute must carry the right number of values for its declared
/// output element count, in `f32` element order.
fn build_consts(nodes: &[GraphNode], id_of: &[(String, u32)]) -> Result<Vec<crate::module::ConstantDecl>, Vec<Diagnostic>> {
    let mut consts = Vec::new();
    let mut const_id = 0u32;
    for (index, node) in nodes.iter().enumerate() {
        if node.op != "const.tensor" {
            continue;
        }
        let Some(values) = node.attrs.get("values") else {
            continue;
        };
        let Some((out_id, out_ty)) = &node.out else {
            continue;
        };
        let path = format!("payload.graph.nodes[{index}].attrs.values");
        let IrType::Tensor { element: Element::F32, shape } = out_ty else {
            return Err(vec![diag(
                "NOVA1006",
                path,
                "a const.tensor payload may only encode an f32 tensor of statically-known dimensions",
            )]);
        };
        let static_extents = shape.rank.is_some()
            && shape.dims.iter().all(|dimension| matches!(dimension, Dimension::Concrete(_)));
        if !static_extents {
            return Err(vec![diag(
                "NOVA1006",
                path,
                "a const.tensor payload needs static dimensions; a partially-symbolic shape cannot be lowered to a constant payload",
            )]);
        }
        let numel: u64 = shape
            .dims
            .iter()
            .map(|dimension| match dimension {
                Dimension::Concrete(extent) => *extent,
                Dimension::Symbolic(_) => unreachable!("static extents checked above"),
            })
            .product();
        let Value::Array(entries) = values else {
            return Err(vec![diag(
                "NOVA1006",
                path,
                "the `values` attribute must be an array of number literals",
            )]);
        };
        if entries.len() as u64 != numel {
            return Err(vec![diag(
                "NOVA1006",
                path,
                format!(
                    "the `values` attribute carries {} values but the declared output type holds {numel} elements",
                    entries.len()
                ),
            )]);
        }
        let mut bytes = Vec::with_capacity(entries.len() * 4);
        for entry in entries {
            let lane = match entry {
                Value::Int(v) => *v as f32,
                Value::Float(v) => *v as f32,
                _ => {
                    return Err(vec![diag(
                        "NOVA1006",
                        path,
                        "the `values` attribute may only contain number literals",
                    )])
                }
            };
            bytes.extend_from_slice(&lane.to_le_bytes());
        }
        let Some(type_id) = type_id_of(id_of, out_id) else {
            return Err(vec![diag(
                "NOVA1006",
                format!("payload.graph.nodes[{index}].out.type"),
                "the const.tensor output type id cannot be resolved",
            )]);
        };
        consts.push(crate::module::ConstantDecl {
            const_id,
            type_id,
            bytes,
        });
        const_id += 1;
    }
    Ok(consts)
}

/// One `build_graph` request, lowered into a validated [`Module`].
///
/// The `plan` argument is the validation result of the request — the
/// [`IrPlan`] the `nova-validate` pipeline emits for it (`validate()`).
/// The builder and the validator share no state, and the builder never
/// trusts the caller: the plan is checked against the request before
/// anything is built.
///
/// # Errors
///
/// Diagnostics carry registered codes only. A structurally impossible
/// situation — a plan that belongs to a different request — is
/// `NOVA7003`; a request whose intent is not `build_graph` is
/// `NOVA5010` (the builder implements only this intent); a request whose
/// payload cannot be read as declared (a missing `inputs`/`nodes`/
/// `outputs`, a node whose operand names nothing produced, an undeclared
/// node output) is `NOVA1006`/`NOVA2001` as the locator names it; a wall
/// of artefacts incomplete per §8 is `NOVA5024`; a graph needing a seed
/// it does not declare is `NOVA5017`.
pub fn build_graph(request: &Request, plan: &IrPlan) -> Result<Module, Vec<Diagnostic>> {
    if request.intent != Intent::BuildGraph {
        return Err(vec![diag(
            "NOVA5010",
            "intent",
            format!(
                "the builder implements the `build_graph` intent; `{}` is out of this unit's scope",
                request.intent.as_str()
            ),
        )]);
    }
    if plan.request_id != request.request_id || plan.intent != request.intent.as_str() {
        return Err(vec![diag(
            "NOVA7003",
            "plan",
            "the plan does not belong to this request; the builder was called with a mismatched validation result",
        )]);
    }
    if !request.requires.externs.is_empty() {
        return Err(vec![diag(
            "NOVA5024",
            "requires.externs",
            "the builder does not materialise external artefacts; a request that references one cannot be built",
        )]);
    }

    let (inputs, nodes, outputs) = parse_graph(request)?;
    let (types, id_of) = build_type_table(&inputs, &nodes);

    // Effects of the union of the ops' catalogue requirements.
    let mut module_effects = BTreeSet::new();
    let ops = build_region_ops(&nodes, &id_of, &mut module_effects)?;
    let consts = build_consts(&nodes, &id_of)?;
    let function_effects: BTreeSet<Effect> = module_effects.clone();

    // Resources: one arena carrying the declared envelope; a compute-tier
    // marker only when the request declares a minimum tier above the
    // published floor; a seed resource only for rand.* ops.
    let mem_budget = request.resources.mem_bytes;
    let declared_tier = request.requires.hardware.as_ref().map(|h| h.min_tier);
    let hardware_min_tier = declared_tier.unwrap_or(Tier::Scalar);
    let needs_seed = nodes.iter().any(|node| node.op.starts_with("rand."));

    let mut resources: Vec<ResourceDecl> = Vec::new();
    resources.push(ResourceDecl {
        id: "scratch".to_owned(),
        kind: ResourceKind::Arena,
        ownership: Ownership::Owned,
        lifetime: Lifetime::Module,
        mem_bytes: mem_budget,
        seed: None,
        hardware: None,
        reuse: false,
    });
    if declared_tier.is_some() && hardware_min_tier.rank() > Tier::Scalar.rank() {
        resources.push(ResourceDecl {
            id: "compute-tier".to_owned(),
            kind: ResourceKind::Arena,
            ownership: Ownership::Owned,
            lifetime: Lifetime::Module,
            mem_bytes: 0,
            seed: None,
            hardware: Some(hardware_min_tier),
            reuse: false,
        });
    }
    if needs_seed {
        let Some(seed) = request.seed else {
            return Err(vec![diag(
                "NOVA5017",
                "seed",
                "the graph uses a rand.* operation but the request declares no seed",
            )]);
        };
        resources.push(ResourceDecl {
            id: "seed".to_owned(),
            kind: ResourceKind::Seed,
            ownership: Ownership::Owned,
            lifetime: Lifetime::Module,
            mem_bytes: 0,
            seed: Some(seed),
            hardware: None,
            reuse: false,
        });
    }

    // Function parameters: the graph inputs, in document order.
    let params: Vec<u32> = inputs
        .iter()
        .map(|input| type_id_of(&id_of, &input.id).expect("every input owns a type id"))
        .collect();

    // Function results: the graph outputs, resolved to their producer's
    // type id. An output naming nothing produced is refused.
    let mut results: Vec<u32> = Vec::with_capacity(outputs.len());
    for (index, output) in outputs.iter().enumerate() {
        match type_id_of(&id_of, output) {
            Some(type_id) => results.push(type_id),
            None => {
                return Err(vec![diag(
                    "NOVA1006",
                    format!("payload.graph.outputs[{index}]"),
                    format!("the output `{output}` names no input and no node"),
                )])
            }
        }
    }

    // Provenance: one record per op, naming the field that produced it —
    // the same path the plan names (`payload.graph.nodes[i].op`).
    let provenance: Vec<OpProvenance> = (0..nodes.len())
        .map(|index| OpProvenance {
            func_id: 0,
            op_index: index as u32,
            request_id: request.request_id.clone(),
            request_path: format!("payload.graph.nodes[{index}].op"),
            intent: plan.intent.clone(),
        })
        .collect();

    let region_budget = BudgetCharge::declared(
        mem_budget,
        nodes.len() as u64,
        request.resources.threads,
        request.resources.wall_ms,
    );

    let module = Module {
        meta: ModuleMeta {
            name: format!("graph-{}", request.request_id),
            producer: "nova-builder".to_owned(),
            toolchain_version: env!("CARGO_PKG_VERSION").to_owned(),
            request_id: Some(request.request_id.clone()),
            ir_schema_version: SCHEMA_VERSION.to_owned(),
        },
        schema_versions: SchemaVersions::published(),
        types,
        consts,
        functions: vec![Function {
            func_id: 0,
            name: "entry".to_owned(),
            params,
            results,
            effects: function_effects,
            regions: vec![Region {
                kind: RegionKind::TensorGraph,
                bound: None,
                budget: region_budget,
                ops,
                regions: Vec::new(),
                contents: None,
            }],
        }],
        resources,
        externs: Vec::new(),
        capabilities: Capabilities {
            effects: module_effects,
            hardware_min_tier,
            budget_mem_bytes: mem_budget,
            binds_to: CAPABILITIES_SCHEMA_ID.to_owned(),
        },
        debug: Some(DebugInfo {
            notes: Vec::new(),
            provenance,
        }),
    };

    // The built module must validate; the diagnostics, if any, are the
    // caller's contract — never masked, never rewritten.
    validate(&module)?;
    Ok(module)
}
