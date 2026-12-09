//! The NOVA reference executor (Phase 5, unit W3).
//!
//! **Not an engine.** This crate implements the `Executor` slot of
//! `nova-agent-interface` by running a *validated* `build_graph` document
//! through the `nova-vm` semantic reference interpreter. It computes real
//! values, and those values are the same values `nova-vm` would produce
//! for the same module — no kernel, no SIMD tier, no engine, no stub.
//!
//! # What this executor does
//!
//! * accepts the document that passed validation (never re-parses bytes,
//!   never trusts a request it has not itself been given);
//! * for `build_graph`, lowers the request with `nova_ir::build_graph`
//!   (the real builder), executes the module with `nova_vm::execute_entry`
//!   (the real reference interpreter), and encodes the report's result
//!   values into the `results` artifact;
//! * reports honest diagnostics (code + message) as an artifact when
//!   execution fails, and sets `ok: false` — never a half-truth.
//!
//! # What this executor does not do
//!
//! * **No other intent.** Any intent other than `build_graph` is refused
//!   with `NOVA7003` (`no_kernel_available`) and `ok: false`. No engine,
//!   inference path, training loop, tokenizer or benchmark executor is
//!   invented here or implied by the presence of this crate.
//! * **No measurement.** Every metric in the produced document is `null`;
//!   nothing is timed and nothing is claimed about speed, capacity or
//!   throughput.
//! * **No `unsafe`, no `libc`, no external crate.**
//! * **No artefact writing.** Nothing is written to disk; no `.nir` is
//!   emitted anywhere.
//! * **Not a substitute for a backend.** The reference interpreter
//!   executes deterministically; that is all it promises.

#![forbid(unsafe_code)]
#![deny(missing_debug_implementations)]

use nova_agent_interface::{Executor, ResultDocument};
use nova_canonical::{Object, Value};
use nova_errors::Diagnostic;
use nova_validate::IrPlan;

/// Why an execution could not produce a value.
#[derive(Debug, Clone, PartialEq)]
struct ExecutionFailure {
    diagnostics: Vec<Diagnostic>,
}

/// The NOVA reference executor. See the crate-level documentation.
#[derive(Debug, Default)]
pub struct NovaVmExecutor;

impl NovaVmExecutor {
    /// Creates a new executor. Stateless; every call is independent.
    pub fn new() -> NovaVmExecutor {
        NovaVmExecutor
    }
}

impl Executor for NovaVmExecutor {
    fn execute(&self, plan: &IrPlan, document: &Value) -> ResultDocument {
        let mut result = ResultDocument::new(plan.request_id.clone(), "graph");
        result.notes.push(
            "executed via the nova-vm semantic reference interpreter; no engine, no kernel, no measurement taken"
                .to_owned(),
        );

        match plan.intent.as_str() {
            "build_graph" => match execute_build_graph(plan, document) {
                Ok(results_artifact) => {
                    result.ok = true;
                    result.artifacts.push(results_artifact);
                    result.notes.push(
                        "the result values are the reference interpreter's output for this module; they are deterministic"
                            .to_owned(),
                    );
                }
                Err(failure) => {
                    result.ok = false;
                    let codes: Vec<String> = failure
                        .diagnostics
                        .iter()
                        .map(|diagnostic| diagnostic.code.clone())
                        .collect();
                    result
                        .notes
                        .push(format!("execution refused: {}", codes.join(", ")));
                    result.artifacts.push(diagnostics_artifact(&failure.diagnostics));
                }
            },
            other => {
                result.ok = false;
                result.notes.push(format!(
                    "the intent `{other}` is not implemented by this reference executor; no engine, no kernel and no training loop exists to serve it"
                ));
                result.artifacts.push(diagnostics_artifact(&[Diagnostic::new(
                    "NOVA7003",
                    format!(
                        "the intent `{other}` is not implemented by the reference executor (`build_graph` only)"
                    ),
                )
                .with_path("intent")]));
            }
        }

        result
    }
}

/// Executes a validated `build_graph` document: lower with the IR builder,
/// run with the reference interpreter, encode the report.
fn execute_build_graph(
    plan: &IrPlan,
    document: &Value,
) -> Result<nova_agent_interface::Artifact, ExecutionFailure> {
    let request = nova_request::validate_envelope(document).map_err(|diagnostics| ExecutionFailure {
        diagnostics,
    })?;
    let module = nova_ir::build_graph(&request, plan).map_err(|diagnostics| ExecutionFailure {
        diagnostics,
    })?;
    let report = nova_vm::execute_entry(&module).map_err(|diagnostics| ExecutionFailure {
        diagnostics,
    })?;
    Ok(result_artifact(&report))
}

/// The `results` artifact: the interpreter's result values, verbatim.
fn result_artifact(report: &nova_vm::ExecutionReport) -> nova_agent_interface::Artifact {
    let mut results = Object::new();
    for (name, value) in &report.results {
        results.insert(name.clone(), encode_value(value));
    }
    let mut steps = Object::new();
    steps.insert("ops_executed", Value::Int(i64::try_from(report.ops_executed).unwrap_or(i64::MAX)));
    steps.insert("steps", Value::Int(i64::try_from(report.steps).unwrap_or(i64::MAX)));
    steps.insert("regions_executed", Value::Int(i64::try_from(report.regions_executed).unwrap_or(i64::MAX)));
    let mut value = Object::new();
    value.insert("values", Value::Object(results));
    value.insert("accounting", Value::Object(steps));
    nova_agent_interface::Artifact {
        id: "results".to_owned(),
        kind: "results".to_owned(),
        value: Value::Object(value),
    }
}

/// The `diagnostics` artifact: the codes and messages of a refusal.
fn diagnostics_artifact(diagnostics: &[Diagnostic]) -> nova_agent_interface::Artifact {
    let entries: Vec<Value> = diagnostics
        .iter()
        .map(|diagnostic| {
            let mut entry = Object::new();
            entry.insert("code", Value::string(diagnostic.code.clone()));
            entry.insert("severity", Value::string(format!("{:?}", diagnostic.severity).to_ascii_lowercase()));
            entry.insert("stage", Value::string(format!("{:?}", diagnostic.stage).to_ascii_lowercase()));
            entry.insert("message", Value::string(diagnostic.message.clone()));
            if let Some(path) = &diagnostic.path {
                entry.insert("path", Value::string(path.clone()));
            }
            Value::Object(entry)
        })
        .collect();
    nova_agent_interface::Artifact {
        id: "diagnostics".to_owned(),
        kind: "diagnostics".to_owned(),
        value: Value::Array(entries),
    }
}

/// Encodes a reference-interpreter value into the canonical `Value` model.
fn encode_value(value: &nova_vm::Value) -> Value {
    match value {
        nova_vm::Value::Scalar(scalar) => scalar_value(scalar),
        nova_vm::Value::Tensor(tensor) => {
            let mut object = Object::new();
            object.insert("kind", Value::string("tensor"));
            object.insert("element", Value::string(element_name(&tensor.element)));
            object.insert(
                "dims",
                Value::Array(tensor.dims.iter().map(|dimension| Value::Int(i64::try_from(*dimension).unwrap_or(i64::MAX))).collect()),
            );
            object.insert(
                "data",
                Value::Array(tensor.data.iter().map(|lane| Value::Float(f64::from(*lane))).collect()),
            );
            Value::Object(object)
        }
        nova_vm::Value::Buffer(buffer) => {
            let mut object = Object::new();
            object.insert("kind", Value::string("buffer"));
            object.insert(
                "bytes",
                Value::Array(buffer.bytes.iter().map(|byte| Value::Int(i64::from(*byte))).collect()),
            );
            Value::Object(object)
        }
        nova_vm::Value::Shape(dims) => {
            let mut object = Object::new();
            object.insert("kind", Value::string("shape"));
            object.insert(
                "dims",
                Value::Array(dims.iter().map(|dimension| Value::Int(i64::try_from(*dimension).unwrap_or(i64::MAX))).collect()),
            );
            Value::Object(object)
        }
    }
}

/// Encodes a reference-interpreter scalar.
fn scalar_value(scalar: &nova_vm::ScalarValue) -> Value {
    match scalar {
        nova_vm::ScalarValue::Bool(value) => {
            let mut object = Object::new();
            object.insert("kind", Value::string("bool"));
            object.insert("value", Value::Bool(*value));
            Value::Object(object)
        }
        nova_vm::ScalarValue::Int(value) => {
            let mut object = Object::new();
            object.insert("kind", Value::string("int"));
            object.insert("value", Value::Int(*value));
            Value::Object(object)
        }
        nova_vm::ScalarValue::UInt(value) => {
            let mut object = Object::new();
            object.insert("kind", Value::string("uint"));
            object.insert("value", Value::Int(i64::try_from(*value).unwrap_or(i64::MAX)));
            Value::Object(object)
        }
        nova_vm::ScalarValue::Float(value) => {
            let mut object = Object::new();
            object.insert("kind", Value::string("float"));
            object.insert("value", Value::Float(*value));
            Value::Object(object)
        }
    }
}

/// The element name of a tensor's element type.
fn element_name(element: &nova_ir::types::Element) -> &'static str {
    element.as_str()
}

/// The intent a `build_graph` request lowers to (`graph`). Kept public so
/// the executor's documentation and the artefact agree on the kind.
pub const BUILD_GRAPH_KIND: &str = "graph";
