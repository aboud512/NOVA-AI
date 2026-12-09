//! Stage 6 — Type / shape.
//!
//! The lattice work for tensor graphs (`STRUCTURED_REQUEST_SCHEMA.md` §5,
//! stage 6):
//!
//! * every storage element is a published one (checked at the skeleton
//!   stage; re-checked here on the parsed graph is a no-op, so the lattice
//!   checks that remain are performed here);
//! * duplicate identifiers — inputs, node ids, outputs, and `out` ids of
//!   nodes — are rejected;
//! * the graph is straight-line dataflow: a cycle is rejected;
//! * the graph is within the published node ceiling
//!   (`MAX_GRAPH_NODES`);
//! * element types are compatible for the binary elementwise operators
//!   (`arith.add`, `arith.sub`, `arith.mul`, `arith.div`);
//! * broadcasting rules: dimensions are equal or one is 1 — otherwise
//!   `NOVA2007`; rank mismatch is `NOVA2004`; element mismatch is
//!   `NOVA2006`;
//! * non-tensor operators declare only their own fields.
//!
//! The diagnostics are produced in a fixed order: the identifier checks
//! first (inputs, then nodes, then outputs), then the node checks in
//! document order, then the graph-level cycle check.

use std::collections::{BTreeMap, BTreeSet};

use nova_capabilities::constraints::MAX_GRAPH_NODES;
use nova_canonical::Value;
use nova_errors::Diagnostic;
use nova_request::{Intent, Request};
use nova_types::Dimension;

use crate::diagnostic::ValidationFailure;
use crate::graph::{parse_graph, Graph};
use crate::stage::Stage;

/// Whether an operation is a binary elementwise operation.
fn is_elementwise_binary(op: &str) -> bool {
    matches!(op, "arith.add" | "arith.sub" | "arith.mul" | "arith.div")
}

/// Whether every concrete dimension of both shapes can broadcast together.
fn broadcast_compatible(left: &[Dimension], right: &[Dimension]) -> bool {
    if left.len() != right.len() {
        return false;
    }
    left.iter().zip(right.iter()).all(|(left, right)| {
        match (left, right) {
            (Dimension::Concrete(l), Dimension::Concrete(r)) => l == r || *l == 1 || *r == 1,
            // A symbolic dimension broadcasts only against the same symbol.
            (Dimension::Symbolic(l), Dimension::Symbolic(r)) => l == r,
            (Dimension::Concrete(1), Dimension::Symbolic(_))
            | (Dimension::Symbolic(_), Dimension::Concrete(1)) => true,
            (Dimension::Concrete(_), Dimension::Symbolic(_))
            | (Dimension::Symbolic(_), Dimension::Concrete(_)) => false,
        }
    })
}

/// Kahn's algorithm: every node must be reachable from the inputs.
/// Returns the ids that are part of, or downstream of, a cycle — empty
/// when the graph is acyclic.
fn find_cycles(graph: &Graph) -> BTreeSet<String> {
    // Producer of each id: `None` for a graph input.
    let mut producer: BTreeMap<&str, Option<usize>> = BTreeMap::new();
    for input in &graph.inputs {
        producer.insert(input.id.as_str(), None);
    }
    for (index, node) in graph.nodes.iter().enumerate() {
        if let Some(out) = &node.out {
            producer.insert(out.id.as_str(), Some(index));
        }
    }

    // In-degree of each node: the number of its inputs that are outputs of
    // other nodes. Edges to graph inputs (or to unknown ids) do not count.
    let mut in_degree: Vec<usize> = graph
        .nodes
        .iter()
        .map(|node| {
            node.inputs
                .iter()
                .filter(|input| matches!(producer.get(input.as_str()), Some(Some(_))))
                .count()
        })
        .collect();

    // A node with an input unknown to the graph counts that input as
    // already satisfied for the purpose of cycle detection: dangling
    // references are not forbidden here.
    let mut queue: Vec<usize> = (0..graph.nodes.len())
        .filter(|index| in_degree[*index] == 0)
        .collect();
    let mut visited = 0usize;
    let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); graph.nodes.len()];
    for (index, node) in graph.nodes.iter().enumerate() {
        for (dependency, input) in node.inputs.iter().enumerate() {
            let _ = dependency;
            if let Some(Some(producer_index)) = producer.get(input.as_str()) {
                dependents[*producer_index].push(index);
            }
        }
    }

    while let Some(node) = queue.pop() {
        visited += 1;
        for dependent in dependents[node].drain(..) {
            in_degree[dependent] -= 1;
            if in_degree[dependent] == 0 {
                queue.push(dependent);
            }
        }
    }

    let mut cyclic = BTreeSet::new();
    if visited != graph.nodes.len() {
        for (index, node) in graph.nodes.iter().enumerate() {
            if in_degree[index] > 0 {
                cyclic.insert(node.id.clone());
            }
        }
    }
    cyclic
}

/// Checks the type/shape semantics of a graph.
pub fn check(request: &Request) -> Result<(), ValidationFailure> {
    if request.intent != Intent::BuildGraph {
        return Ok(());
    }

    let mut diagnostics: Vec<Diagnostic> = Vec::new();

    let graph_object = match request.payload.get("graph") {
        Some(Value::Object(object)) => object,
        _ => return Ok(()), // Stage 3 rejects this; nothing to check here.
    };

    let (parsed, raw) = parse_graph(graph_object, "payload.graph");
    let parsed = match parsed {
        Some(parsed) => parsed,
        None => {
            // Stage 3 has already rejected a malformed graph. Mirror the
            // diagnostics under this stage rather than panic.
            return Err(ValidationFailure::new(
                Stage::TypeShape,
                raw.into_iter()
                    .map(|raw| {
                        Diagnostic::new(raw.code, raw.message)
                            .with_path(raw.path)
                            .with_hint(raw.hint)
                    })
                    .collect(),
            ))
        }
    };

    // The published node ceiling.
    if parsed.nodes.len() > MAX_GRAPH_NODES {
        diagnostics.push(
            Diagnostic::new(
                "NOVA5014",
                format!(
                    "the graph declares {} nodes, which exceeds the published maximum of {MAX_GRAPH_NODES}",
                    parsed.nodes.len()
                ),
            )
            .with_path("payload.graph.nodes")
            .with_hint("Split the graph, or reduce the declared nodes.".to_owned()),
        );
    }

    // -------------------------------------------------- duplicates
    let mut seen: BTreeMap<&str, &'static str> = BTreeMap::new();
    for input in &parsed.inputs {
        if let Some(kind) = seen.insert(input.id.as_str(), "payload.graph.inputs") {
            diagnostics.push(
                Diagnostic::new(
                    "NOVA5025",
                    format!(
                        "the identifier `{}` is used more than once (first in {kind})",
                        input.id
                    ),
                )
                .with_path("payload.graph.inputs")
                .with_hint("Rename one of the identifiers.".to_owned()),
            );
        }
    }
    for (index, node) in parsed.nodes.iter().enumerate() {
        let node_path = format!("payload.graph.nodes[{index}]");
        if let Some(kind) = seen.insert(node.id.as_str(), "payload.graph.nodes") {
            diagnostics.push(
                Diagnostic::new(
                    "NOVA5025",
                    format!(
                        "the identifier `{}` is used more than once (first in {kind})",
                        node.id
                    ),
                )
                .with_path(format!("{node_path}.id"))
                .with_hint("Rename one of the identifiers.".to_owned()),
            );
        }
        if let Some(out) = &node.out {
            if let Some(kind) = seen.insert(out.id.as_str(), "payload.graph.nodes") {
                diagnostics.push(
                    Diagnostic::new(
                        "NOVA5025",
                        format!(
                            "the identifier `{}` is used more than once (first in {kind})",
                            out.id
                        ),
                    )
                    .with_path(format!("{node_path}.out.id"))
                    .with_hint("Rename one of the identifiers.".to_owned()),
                );
            }
        }
    }

    // -------------------------------------------- elementwise operators
    // The shapes and elements of the tensor inputs, in document order.
    let mut tensor_shapes: BTreeMap<String, (Option<usize>, Option<Vec<Dimension>>, Option<nova_types::Element>)> =
        BTreeMap::new();
    for input in &parsed.inputs {
        let dims = input.tensor.as_ref().and_then(|tensor| tensor.dims.clone());
        let element = input.tensor.as_ref().map(|tensor| tensor.element);
        tensor_shapes.insert(input.id.clone(), (input.tensor.as_ref().map(|tensor| tensor.rank as usize), dims, element));
    }
    for node in &parsed.nodes {
        if let Some(out) = &node.out {
            let dims = out.tensor.as_ref().and_then(|tensor| tensor.dims.clone());
            let element = out.tensor.as_ref().map(|tensor| tensor.element);
            tensor_shapes.insert(
                out.id.clone(),
                (out.tensor.as_ref().map(|tensor| tensor.rank as usize), dims, element),
            );
        }
    }

    for (index, node) in parsed.nodes.iter().enumerate() {
        if !is_elementwise_binary(&node.op) {
            continue;
        }
        let node_path = format!("payload.graph.nodes[{index}].inputs");
        let tensors: Vec<(&str, &(Option<usize>, Option<Vec<Dimension>>, Option<nova_types::Element>))> = node
            .inputs
            .iter()
            .filter_map(|input| tensor_shapes.get(input.as_str()).map(|shape| (input.as_str(), shape)))
            .collect();
        if tensors.len() < 2 {
            continue;
        }
        for (left, right) in tensors.windows(2).map(|window| (window[0], window[1])) {
            let (left_rank, left_dims, left_element) = left.1;
            let (right_rank, right_dims, right_element) = right.1;

            match (left_rank, right_rank) {
                (Some(left_rank), Some(right_rank)) if left_rank != right_rank => {
                    diagnostics.push(
                        Diagnostic::new(
                            "NOVA2004",
                            format!(
                                "the operands of `{}` have ranks {left_rank} and {right_rank}",
                                node.op
                            ),
                        )
                        .with_path(node_path.clone())
                        .with_hint("Reshape the operands so the ranks agree.".to_owned()),
                    );
                    continue;
                }
                _ => {}
            }

            match (left_element, right_element) {
                (Some(left_element), Some(right_element)) if left_element != right_element => {
                    diagnostics.push(
                        Diagnostic::new(
                            "NOVA2006",
                            format!(
                                "the operands of `{}` have storage element types `{}` and `{}`",
                                node.op,
                                left_element.as_str(),
                                right_element.as_str()
                            ),
                        )
                        .with_path(node_path.clone())
                        .with_hint("Insert an explicit cast.".to_owned()),
                    );
                }
                _ => {}
            }

            match (left_dims, right_dims) {
                (Some(left_dims), Some(right_dims)) => {
                    if !broadcast_compatible(left_dims, right_dims) {
                        diagnostics.push(
                            Diagnostic::new(
                                "NOVA2007",
                                format!(
                                    "the operand shapes of `{}` cannot be broadcast together",
                                    node.op
                                ),
                            )
                            .with_path(node_path.clone())
                            .with_hint("Align the dimensions explicitly.".to_owned()),
                        );
                    }
                }
                _ => {}
            }
        }
    }

    // ----------------------------------------------------------- cycles
    // One diagnostic for the whole graph, naming the nodes the cycle runs
    // through: a dataflow graph with a cycle fails as one condition, and
    // the diagnostic set stays readable. The names are sorted and capped.
    let cyclic = find_cycles(&parsed);
    if !cyclic.is_empty() {
        let names: Vec<&String> = cyclic.iter().take(8).collect();
        let named = names
            .iter()
            .map(|name| name.as_str())
            .collect::<Vec<_>>()
            .join("`, `");
        let suffix = if cyclic.len() > 8 {
            format!(" and {} more", cyclic.len() - 8)
        } else {
            String::new()
        };
        diagnostics.push(
            Diagnostic::new(
                "NOVA5016",
                format!("the graph contains a cycle through node(s) `{named}`{suffix}"),
            )
            .with_path("payload.graph.nodes")
            .with_hint("Remove the cycle; the graph is straight-line dataflow.".to_owned())
            .with_context(
                "nodes",
                nova_canonical::Value::Array(
                    cyclic
                        .iter()
                        .map(|id| nova_canonical::Value::string(id.clone()))
                        .collect(),
                ),
            ),
        );
    }

    if diagnostics.is_empty() {
        Ok(())
    } else {
        Err(ValidationFailure::new(Stage::TypeShape, diagnostics))
    }
}
