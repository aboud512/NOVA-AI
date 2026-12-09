//! Stage 5 — Resource.
//!
//! The request's declared envelope against the session's envelope
//! (`STRUCTURED_REQUEST_SCHEMA.md` §5, stage 5):
//!
//! * `resources.mem_bytes` must fit `mem_bytes` of the session envelope;
//! * `resources.threads` must fit the session allowance and the published
//!   platform ceiling (`MAX_THREADS`);
//! * `resources.wall_ms` must fit the session wall-clock budget;
//! * a shape-driven memory estimate of the graph, where every dimension is
//!   concrete, is checked against the session envelope too — an estimate
//!   that cannot fit is refused with `NOVA4001`, not aborted, not mapped
//!   and not allocated.
//!
//! Dimensions that are symbolic are not estimated: the estimate is partial
//! by construction, and it never materialises a tensor.
//!
//! The diagnostics are produced in a fixed order: memory, threads,
//! wall clock.

use nova_capabilities::constraints::MAX_THREADS;
use nova_canonical::{Object, Value};
use nova_errors::Diagnostic;
use nova_request::Request;
use nova_session::ResourceEnvelope;
use nova_types::{Dimension, Element};

use crate::diagnostic::ValidationFailure;
use crate::stage::Stage;

/// The storage element size in bytes.
fn element_size(element: Element) -> u64 {
    match element {
        Element::I8 | Element::U8 => 1,
        Element::F16 | Element::Bf16 => 2,
        Element::F32 | Element::I32 => 4,
        Element::F64 => 8,
    }
}

/// A byte figure for a shape, when every dimension is concrete.
fn shape_bytes(dims: &[Dimension], element: Element) -> Option<u64> {
    let mut elements: u64 = 1;
    for dimension in dims {
        match dimension {
            Dimension::Concrete(extent) => {
                elements = elements.checked_mul(*extent)?;
            }
            Dimension::Symbolic(_) => return None,
        }
    }
    elements.checked_mul(element_size(element))
}

/// The estimate of the concrete tensors a graph declares.
///
/// Only dimensions that are all concrete contribute; a symbolic dimension
/// makes its tensor not statically estimable, and an unestimable tensor is
/// left out rather than guessed at.
fn graph_estimate(request: &Request) -> u64 {
    let Some(Value::Object(graph)) = request.payload.get("graph") else {
        return 0;
    };

    let mut total: u64 = 0;
    let mut add_tensor_object = |tensor_object: &Object| {
        let Some(Value::Str(element_name)) = tensor_object.get("element") else {
            return;
        };
        let Some(element) = Element::ALL
            .iter()
            .find(|element| element.as_str() == element_name.as_str())
        else {
            return;
        };

        let dims: Option<Vec<Dimension>> = match tensor_object.get("shape") {
            Some(Value::Array(entries)) => entries
                .iter()
                .map(|entry| match entry {
                    Value::Int(extent) if *extent >= 0 => {
                        Some(Dimension::Concrete(*extent as u64))
                    }
                    Value::Str(name) => nova_types::ShapeSymbol::ALL
                        .iter()
                        .find(|symbol| symbol.as_str() == name.as_str())
                        .map(|symbol| Dimension::Symbolic(*symbol)),
                    _ => None,
                })
                .collect(),
            Some(_) => None,
            None => None,
        };

        if let Some(dims) = dims {
            if let Some(bytes) = shape_bytes(&dims, *element) {
                total = total.saturating_add(bytes);
            }
        }
    };

    // Inputs and node outputs, in document order.
    if let Some(Value::Array(inputs)) = graph.get("inputs") {
        for entry in inputs {
            if let Some(Value::Object(type_object)) = entry.get("type") {
                add_tensor_object(type_object);
            }
        }
    }
    if let Some(Value::Array(nodes)) = graph.get("nodes") {
        for entry in nodes {
            if let Some(Value::Object(out_object)) = entry.get("out") {
                if let Some(Value::Object(type_object)) = out_object.get("type") {
                    add_tensor_object(type_object);
                }
            }
        }
    }
    total
}

/// Checks the declared resources against the session envelope.
pub fn check(
    request: &Request,
    envelope: &ResourceEnvelope,
) -> Result<(), ValidationFailure> {
    let mut diagnostics: Vec<Diagnostic> = Vec::new();
    let resources = &request.resources;

    // 1. Memory: the declared envelope against the session envelope, and
    //    the shape-driven estimate of the concrete tensors.
    if resources.mem_bytes > envelope.mem_bytes {
        diagnostics.push(
            Diagnostic::new(
                "NOVA4001",
                format!(
                    "the request declares {} bytes, which exceeds the session envelope of {} bytes",
                    resources.mem_bytes, envelope.mem_bytes
                ),
            )
            .with_path("resources.mem_bytes")
            .with_hint("Reduce the request, or request a larger envelope.".to_owned())
            .with_context(
                "requested",
                nova_canonical::Value::Int(resources.mem_bytes as i64),
            )
            .with_context(
                "envelope",
                nova_canonical::Value::Int(envelope.mem_bytes as i64),
            ),
        );
    }

    let estimate = graph_estimate(request);
    if estimate > envelope.mem_bytes {
        diagnostics.push(
            Diagnostic::new(
                "NOVA4001",
                format!(
                    "the concrete tensors of the graph estimate to {estimate} bytes, which exceeds the session envelope of {} bytes",
                    envelope.mem_bytes
                ),
            )
            .with_path("payload.graph")
            .with_hint("Reduce the tensor sizes, or request a larger envelope.".to_owned())
            .with_context(
                "estimate_bytes",
                nova_canonical::Value::Int(estimate as i64),
            )
            .with_context(
                "envelope",
                nova_canonical::Value::Int(envelope.mem_bytes as i64),
            ),
        );
    }

    // 2. Threads: the session allowance and the published ceiling.
    if resources.threads > envelope.threads {
        diagnostics.push(
            Diagnostic::new(
                "NOVA4022",
                format!(
                    "the request declares {} threads, which exceeds the session allowance of {}",
                    resources.threads, envelope.threads
                ),
            )
            .with_path("resources.threads")
            .with_hint("Reduce the request's parallelism, or widen the envelope.".to_owned())
            .with_context(
                "requested",
                nova_canonical::Value::Int(i64::from(resources.threads)),
            )
            .with_context(
                "envelope",
                nova_canonical::Value::Int(i64::from(envelope.threads)),
            ),
        );
    } else if resources.threads > MAX_THREADS {
        diagnostics.push(
            Diagnostic::new(
                "NOVA4022",
                format!(
                    "the request declares {} threads, which exceeds the published ceiling of {MAX_THREADS}",
                    resources.threads
                ),
            )
            .with_path("resources.threads")
            .with_hint("Reduce the request's parallelism to the published ceiling.".to_owned())
            .with_context(
                "requested",
                nova_canonical::Value::Int(i64::from(resources.threads)),
            )
            .with_context(
                "max_threads",
                nova_canonical::Value::Int(i64::from(MAX_THREADS)),
            ),
        );
    }

    // 3. Wall clock.
    if resources.wall_ms > envelope.wall_ms {
        diagnostics.push(
            Diagnostic::new(
                "NOVA4023",
                format!(
                    "the request declares {} ms of wall clock, which exceeds the session budget of {} ms",
                    resources.wall_ms, envelope.wall_ms
                ),
            )
            .with_path("resources.wall_ms")
            .with_hint("Reduce the request, or request a longer budget.".to_owned())
            .with_context(
                "requested",
                nova_canonical::Value::Int(resources.wall_ms as i64),
            )
            .with_context(
                "envelope",
                nova_canonical::Value::Int(envelope.wall_ms as i64),
            ),
        );
    }

    if diagnostics.is_empty() {
        Ok(())
    } else {
        Err(ValidationFailure::new(Stage::Resource, diagnostics))
    }
}
