//! The typed view of a payload `graph` object.
//!
//! Both the schema stage and the type/shape stage read the graph. This
//! module parses the `graph` object once into a typed structure and keeps
//! the emitted diagnostics and their paths in the two callers' stage —
//! stage 3 for the skeleton, stage 6 for the lattice. Nothing here creates a
//! tensor, allocates a buffer or resolves a symbol: it is a reading of the
//! document, never a step of execution.

use nova_canonical::Value;
use nova_types::{Dimension, Element, ShapeSymbol};

/// One dimension of a shape, as written in the document.
pub type GraphDimension = Dimension;

/// A tensor-typed field of the graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphTensor {
    /// The storage element type.
    pub element: Element,
    /// The declared rank.
    pub rank: u8,
    /// The declared dimensions; `None` when the shape is absent.
    pub dims: Option<Vec<GraphDimension>>,
}

/// One entry of the graph's `inputs` or of a node's `out`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphIo {
    /// The entry's identifier.
    pub id: String,
    /// The `type` object, parsed shallowly.
    pub tensor: Option<GraphTensor>,
}

/// One node of the graph.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphNode {
    /// The node's identifier.
    pub id: String,
    /// The operation id, exactly as written.
    pub op: String,
    /// The ids this node reads, in order.
    pub inputs: Vec<String>,
    /// The declared output, when present.
    pub out: Option<GraphIo>,
}

/// The graph, parsed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Graph {
    /// The declared inputs, in document order.
    pub inputs: Vec<GraphIo>,
    /// The nodes, in document order.
    pub nodes: Vec<GraphNode>,
    /// The declared outputs, in document order.
    pub outputs: Vec<String>,
}

/// A single diagnostic the two stages can attribute to their own stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawDiagnostic {
    /// The registered code.
    pub code: &'static str,
    /// The locator of the fault.
    pub path: String,
    /// What went wrong.
    pub message: String,
    /// A machine-usable suggestion.
    pub hint: String,
}

/// Parses a shape dimension: an integer extent or a published symbol.
///
/// Returns `Err(code, message)` for a dimension that is neither.
fn parse_dimension(value: &Value) -> Result<GraphDimension, (&'static str, String)> {
    match value {
        Value::Int(extent) if *extent >= 0 => Ok(Dimension::Concrete(*extent as u64)),
        Value::Int(extent) => Err((
            "NOVA2002",
            format!("the dimension `{extent}` is negative"),
        )),
        Value::Str(name) => match ShapeSymbol::ALL
            .iter()
            .find(|symbol| name == symbol.as_str())
        {
            Some(symbol) => Ok(Dimension::Symbolic(*symbol)),
            None => Err((
                "NOVA2009",
                format!(
                    "`{name}` is not a published shape symbol; the published set is \
                     batch, seq, d_model, d_ff, vocab"
                ),
            )),
        },
        _ => Err((
            "NOVA2001",
            "a shape dimension must be an integer extent or a published symbol".to_owned(),
        )),
    }
}

/// Parses the storage element type of a tensor.
///
/// Returns the element, or the raw element name if it is not published.
fn parse_element(name: &str) -> Option<Element> {
    Element::ALL
        .iter()
        .find(|element| name == element.as_str())
        .copied()
}

/// Parses a `type` object into a [`GraphTensor`].
///
/// `path` is the JSON-pointer-like locator of the `type` field, used in the
/// diagnostics. Diagnostics are collected, not thrown.
pub fn parse_tensor(
    object: &nova_canonical::Object,
    path: &str,
    diagnostics: &mut Vec<RawDiagnostic>,
) -> Option<GraphTensor> {
    let mut ok = true;

    let kind = match object.get("kind") {
        Some(Value::Str(kind)) => kind.as_str(),
        Some(_) => {
            diagnostics.push(RawDiagnostic {
                code: "NOVA2001",
                path: format!("{path}.kind"),
                message: "the `kind` field must be a string".to_owned(),
                hint: "Use `tensor` or `buffer`.".to_owned(),
            });
            ok = false;
            "tensor"
        }
        None => {
            diagnostics.push(RawDiagnostic {
                code: "NOVA1006",
                path: format!("{path}.kind"),
                message: "the `type` object is missing the `kind` field".to_owned(),
                hint: "Use `tensor` or `buffer`.".to_owned(),
            });
            ok = false;
            "tensor"
        }
    };

    if !matches!(kind, "tensor" | "buffer") {
        diagnostics.push(RawDiagnostic {
            code: "NOVA1003",
            path: format!("{path}.kind"),
            message: format!("`{kind}` is not a published composite kind"),
            hint: "Use `tensor` or `buffer`.".to_owned(),
        });
        ok = false;
    }

    let element_name = match object.get("element") {
        Some(Value::Str(name)) => Some(name.clone()),
        Some(_) => {
            diagnostics.push(RawDiagnostic {
                code: "NOVA2001",
                path: format!("{path}.element"),
                message: "the `element` field must be a string".to_owned(),
                hint: "Use one of the published storage element types.".to_owned(),
            });
            ok = false;
            None
        }
        None => {
            diagnostics.push(RawDiagnostic {
                code: "NOVA1006",
                path: format!("{path}.element"),
                message: "the `type` object is missing the `element` field".to_owned(),
                hint: "Use one of the published storage element types.".to_owned(),
            });
            ok = false;
            None
        }
    };

    let element = element_name.as_deref().and_then(parse_element);
    if let Some(name) = &element_name {
        if element.is_none() {
            diagnostics.push(RawDiagnostic {
                code: "NOVA1003",
                path: format!("{path}.element"),
                message: format!(
                    "`{name}` is not a published storage element type; the published set is \
                     f32, f16, bf16, i8, u8, i32, f64"
                ),
                hint: "Use a published storage element type.".to_owned(),
            });
            ok = false;
        }
    }

    let rank = match object.get("rank") {
        Some(Value::Int(rank)) if *rank >= 0 && *rank <= u8::MAX as i64 => {
            Some(u8::try_from(*rank).unwrap_or(0))
        }
        Some(Value::Int(_)) => {
            diagnostics.push(RawDiagnostic {
                code: "NOVA2002",
                path: format!("{path}.rank"),
                message: "the `rank` is out of range for a tensor rank".to_owned(),
                hint: "Use a rank between 0 and 255.".to_owned(),
            });
            ok = false;
            None
        }
        Some(_) => {
            diagnostics.push(RawDiagnostic {
                code: "NOVA2001",
                path: format!("{path}.rank"),
                message: "the `rank` field must be an integer".to_owned(),
                hint: "Use a rank between 0 and 255.".to_owned(),
            });
            ok = false;
            None
        }
        None => {
            if kind == "tensor" {
                diagnostics.push(RawDiagnostic {
                    code: "NOVA1006",
                    path: format!("{path}.rank"),
                    message: "the `type` object is missing the `rank` field".to_owned(),
                    hint: "Declare the tensor's rank.".to_owned(),
                });
                ok = false;
            }
            None
        }
    };

    let dims = match object.get("shape") {
        Some(Value::Array(entries)) => {
            let mut dims = Vec::with_capacity(entries.len());
            for (index, entry) in entries.iter().enumerate() {
                match parse_dimension(entry) {
                    Ok(dimension) => dims.push(dimension),
                    Err((code, message)) => {
                        diagnostics.push(RawDiagnostic {
                            code,
                            path: format!("{path}.shape[{index}]"),
                            message,
                            hint: "Use an integer extent or a published shape symbol."
                                .to_owned(),
                        });
                        ok = false;
                    }
                }
            }
            // The declared rank and the number of dimensions must agree.
            if let Some(rank) = rank {
                if dims.len() != rank as usize {
                    diagnostics.push(RawDiagnostic {
                        code: "NOVA2002",
                        path: format!("{path}.shape"),
                        message: format!(
                            "the shape has {} dimensions but the declared rank is {rank}",
                            dims.len()
                        ),
                        hint: "Make the rank and the shape agree.".to_owned(),
                    });
                    ok = false;
                }
            }
            Some(dims)
        }
        Some(_) => {
            diagnostics.push(RawDiagnostic {
                code: "NOVA2001",
                path: format!("{path}.shape"),
                message: "the `shape` field must be an array".to_owned(),
                hint: "Declare the dimensions as an array.".to_owned(),
            });
            ok = false;
            None
        }
        None => None,
    };

    if ok {
        Some(GraphTensor {
            element: element?,
            // A `buffer` carries no rank; the lattice needs one, so a
            // buffer is represented with rank zero.
            rank: rank.unwrap_or(0),
            dims,
        })
    } else {
        None
    }
}

/// Parses an `inputs`/`nodes`/`outputs`-shaped graph object.
///
/// Returns the parsed graph and the diagnostics found; the caller attributes
/// each diagnostic to its stage.
pub fn parse_graph(
    graph: &nova_canonical::Object,
    path: &str,
) -> (Option<Graph>, Vec<RawDiagnostic>) {
    let mut diagnostics: Vec<RawDiagnostic> = Vec::new();

    let inputs = match graph.get("inputs") {
        Some(Value::Array(entries)) => {
            let mut inputs = Vec::with_capacity(entries.len());
            for (index, entry) in entries.iter().enumerate() {
                let entry_path = format!("{path}.inputs[{index}]");
                match parse_io(entry, &entry_path, &mut diagnostics) {
                    Some(io) => inputs.push(io),
                    None => {}
                }
            }
            inputs
        }
        Some(_) => {
            diagnostics.push(RawDiagnostic {
                code: "NOVA2001",
                path: format!("{path}.inputs"),
                message: "the `inputs` field must be an array".to_owned(),
                hint: "Send the graph's inputs as an array.".to_owned(),
            });
            Vec::new()
        }
        None => {
            diagnostics.push(RawDiagnostic {
                code: "NOVA1006",
                path: format!("{path}.inputs"),
                message: "the graph is missing the `inputs` field".to_owned(),
                hint: "Declare the graph's inputs.".to_owned(),
            });
            Vec::new()
        }
    };

    let nodes = match graph.get("nodes") {
        Some(Value::Array(entries)) => {
            let mut nodes = Vec::with_capacity(entries.len());
            for (index, entry) in entries.iter().enumerate() {
                let node_path = format!("{path}.nodes[{index}]");
                match parse_node(entry, &node_path, &mut diagnostics) {
                    Some(node) => nodes.push(node),
                    None => {}
                }
            }
            nodes
        }
        Some(_) => {
            diagnostics.push(RawDiagnostic {
                code: "NOVA2001",
                path: format!("{path}.nodes"),
                message: "the `nodes` field must be an array".to_owned(),
                hint: "Send the graph's nodes as an array.".to_owned(),
            });
            Vec::new()
        }
        None => {
            diagnostics.push(RawDiagnostic {
                code: "NOVA1006",
                path: format!("{path}.nodes"),
                message: "the graph is missing the `nodes` field".to_owned(),
                hint: "Declare the graph's nodes.".to_owned(),
            });
            Vec::new()
        }
    };

    let outputs = match graph.get("outputs") {
        Some(Value::Array(entries)) => {
            let mut outputs = Vec::with_capacity(entries.len());
            for (index, entry) in entries.iter().enumerate() {
                match entry {
                    Value::Str(id) if !id.is_empty() => outputs.push(id.clone()),
                    Value::Str(_) => {
                        diagnostics.push(RawDiagnostic {
                            code: "NOVA1007",
                            path: format!("{path}.outputs[{index}]"),
                            message: "an output id must not be empty".to_owned(),
                            hint: "Use the id of the producing input or node.".to_owned(),
                        });
                    }
                    _ => {
                        diagnostics.push(RawDiagnostic {
                            code: "NOVA2001",
                            path: format!("{path}.outputs[{index}]"),
                            message: "each entry of `outputs` must be a string".to_owned(),
                            hint: "Use the id of the producing input or node.".to_owned(),
                        });
                    }
                }
            }
            outputs
        }
        Some(_) => {
            diagnostics.push(RawDiagnostic {
                code: "NOVA2001",
                path: format!("{path}.outputs"),
                message: "the `outputs` field must be an array".to_owned(),
                hint: "Send the graph's outputs as an array.".to_owned(),
            });
            Vec::new()
        }
        None => {
            diagnostics.push(RawDiagnostic {
                code: "NOVA1006",
                path: format!("{path}.outputs"),
                message: "the graph is missing the `outputs` field".to_owned(),
                hint: "Declare the graph's outputs.".to_owned(),
            });
            Vec::new()
        }
    };

    if diagnostics.is_empty() {
        (
            Some(Graph {
                inputs,
                nodes,
                outputs,
            }),
            Vec::new(),
        )
    } else {
        (None, diagnostics)
    }
}

/// Parses one `id`/`type` pair of the graph.
fn parse_io(
    entry: &Value,
    path: &str,
    diagnostics: &mut Vec<RawDiagnostic>,
) -> Option<GraphIo> {
    let object = match entry {
        Value::Object(object) => object,
        _ => {
            diagnostics.push(RawDiagnostic {
                code: "NOVA2001",
                path: path.to_owned(),
                message: "each input must be an object".to_owned(),
                hint: "Send `{ \"id\": ..., \"type\": { ... } }`.".to_owned(),
            });
            return None;
        }
    };

    let id = match object.get("id") {
        Some(Value::Str(id)) if !id.is_empty() => id.clone(),
        Some(Value::Str(_)) => {
            diagnostics.push(RawDiagnostic {
                code: "NOVA1007",
                path: format!("{path}.id"),
                message: "an input id must not be empty".to_owned(),
                hint: "Use a non-empty identifier.".to_owned(),
            });
            String::new()
        }
        Some(_) => {
            diagnostics.push(RawDiagnostic {
                code: "NOVA2001",
                path: format!("{path}.id"),
                message: "the `id` field must be a string".to_owned(),
                hint: "Use a non-empty identifier.".to_owned(),
            });
            String::new()
        }
        None => {
            diagnostics.push(RawDiagnostic {
                code: "NOVA1006",
                path: format!("{path}.id"),
                message: "an input is missing the `id` field".to_owned(),
                hint: "Name the input.".to_owned(),
            });
            String::new()
        }
    };

    let tensor = match object.get("type") {
        Some(Value::Object(tensor_object)) => {
            parse_tensor(tensor_object, &format!("{path}.type"), diagnostics)
        }
        Some(_) => {
            diagnostics.push(RawDiagnostic {
                code: "NOVA2001",
                path: format!("{path}.type"),
                message: "the `type` field must be an object".to_owned(),
                hint: "Declare the tensor's type.".to_owned(),
            });
            None
        }
        None => {
            diagnostics.push(RawDiagnostic {
                code: "NOVA1006",
                path: format!("{path}.type"),
                message: "an input is missing the `type` field".to_owned(),
                hint: "Declare the tensor's type.".to_owned(),
            });
            None
        }
    };

    Some(GraphIo { id, tensor })
}

/// Parses one node of the graph.
fn parse_node(
    entry: &Value,
    path: &str,
    diagnostics: &mut Vec<RawDiagnostic>,
) -> Option<GraphNode> {
    let object = match entry {
        Value::Object(object) => object,
        _ => {
            diagnostics.push(RawDiagnostic {
                code: "NOVA2001",
                path: path.to_owned(),
                message: "each node must be an object".to_owned(),
                hint: "Send `{ \"id\": ..., \"op\": ..., \"inputs\": [...] }`.".to_owned(),
            });
            return None;
        }
    };

    let id = match object.get("id") {
        Some(Value::Str(id)) if !id.is_empty() => id.clone(),
        Some(Value::Str(_)) => {
            diagnostics.push(RawDiagnostic {
                code: "NOVA1007",
                path: format!("{path}.id"),
                message: "a node id must not be empty".to_owned(),
                hint: "Use a non-empty identifier.".to_owned(),
            });
            String::new()
        }
        Some(_) => {
            diagnostics.push(RawDiagnostic {
                code: "NOVA2001",
                path: format!("{path}.id"),
                message: "the `id` field must be a string".to_owned(),
                hint: "Use a non-empty identifier.".to_owned(),
            });
            String::new()
        }
        None => {
            diagnostics.push(RawDiagnostic {
                code: "NOVA1006",
                path: format!("{path}.id"),
                message: "a node is missing the `id` field".to_owned(),
                hint: "Name the node.".to_owned(),
            });
            String::new()
        }
    };

    let op = match object.get("op") {
        Some(Value::Str(op)) if !op.is_empty() => op.clone(),
        Some(Value::Str(_)) => {
            diagnostics.push(RawDiagnostic {
                code: "NOVA1007",
                path: format!("{path}.op"),
                message: "a node op must not be empty".to_owned(),
                hint: "Use the id of a catalogue operation.".to_owned(),
            });
            String::new()
        }
        Some(_) => {
            diagnostics.push(RawDiagnostic {
                code: "NOVA2001",
                path: format!("{path}.op"),
                message: "the `op` field must be a string".to_owned(),
                hint: "Use the id of a catalogue operation.".to_owned(),
            });
            String::new()
        }
        None => {
            diagnostics.push(RawDiagnostic {
                code: "NOVA1006",
                path: format!("{path}.op"),
                message: "a node is missing the `op` field".to_owned(),
                hint: "Name the operation the node performs.".to_owned(),
            });
            String::new()
        }
    };

    let inputs = match object.get("inputs") {
        Some(Value::Array(entries)) => {
            let mut inputs = Vec::with_capacity(entries.len());
            for (index, entry) in entries.iter().enumerate() {
                match entry {
                    Value::Str(id) => inputs.push(id.clone()),
                    _ => diagnostics.push(RawDiagnostic {
                        code: "NOVA2001",
                        path: format!("{path}.inputs[{index}]"),
                        message: "each entry of a node's `inputs` must be a string".to_owned(),
                        hint: "Use the id of the producing input or node.".to_owned(),
                    }),
                }
            }
            inputs
        }
        Some(_) => {
            diagnostics.push(RawDiagnostic {
                code: "NOVA2001",
                path: format!("{path}.inputs"),
                message: "the node's `inputs` field must be an array".to_owned(),
                hint: "Declare the node's operands.".to_owned(),
            });
            Vec::new()
        }
        None => Vec::new(),
    };

    match object.get("attrs") {
        Some(Value::Object(_)) | None => {}
        Some(_) => {
            diagnostics.push(RawDiagnostic {
                code: "NOVA2001",
                path: format!("{path}.attrs"),
                message: "the `attrs` field must be an object".to_owned(),
                hint: "Declare the node attributes as an object.".to_owned(),
            });
        }
    }

    let out = match object.get("out") {
        Some(Value::Object(out_object)) => {
            let out_path = format!("{path}.out");
            let id = match out_object.get("id") {
                Some(Value::Str(id)) if !id.is_empty() => id.clone(),
                _ => String::new(),
            };
            let tensor = match out_object.get("type") {
                Some(Value::Object(type_object)) => {
                    parse_tensor(type_object, &format!("{out_path}.type"), diagnostics)
                }
                _ => None,
            };
            Some(GraphIo { id, tensor })
        }
        Some(_) => {
            diagnostics.push(RawDiagnostic {
                code: "NOVA2001",
                path: format!("{path}.out"),
                message: "the `out` field must be an object".to_owned(),
                hint: "Declare the node's output.".to_owned(),
            });
            None
        }
        None => None,
    };

    Some(GraphNode {
        id,
        op,
        inputs,
        out,
    })
}
