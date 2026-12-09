//! Stage 1 — Envelope.
//!
//! Envelope checks only (`STRUCTURED_REQUEST_SCHEMA.md` §5, stage 1):
//!
//! * the schema id is the one this instance implements;
//! * the required envelope fields are present;
//! * the identifier's form;
//! * the types of the envelope fields.
//!
//! Deserialisation — ranges, enumerations, canonical form of the payload —
//! is stage 2's work and is deliberately not done here.
//!
//! The diagnostics are produced in a fixed order: the schema id first, then
//! the fields in envelope order, with unknown envelope fields reported in
//! the document's key order (the canonical key order). The same document
//! therefore always yields the same diagnostics in the same order.

use nova_canonical::Value;
use nova_errors::Diagnostic;

use crate::diagnostic::ValidationFailure;
use crate::stage::Stage;

/// The envelope field names this reader accepts.
const ENVELOPE_FIELDS: [&str; 9] = [
    "schema",
    "request_id",
    "client",
    "intent",
    "requires",
    "resources",
    "seed",
    "payload",
    "min_reader_version",
];

/// The published intents, in the order the schema lists them.
const INTENTS: [&str; 6] = [
    "describe_model",
    "build_graph",
    "configure_inference",
    "configure_training",
    "run_benchmark",
    "inspect",
];

/// Checks the envelope of a document.
pub fn check(document: &Value) -> Result<(), ValidationFailure> {
    let mut diagnostics: Vec<Diagnostic> = Vec::new();

    let object = match document {
        Value::Object(object) => object,
        _ => {
            return Err(ValidationFailure::new(
                Stage::Envelope,
                vec![Diagnostic::new(
                    "NOVA2001",
                    "the request document must be a JSON object",
                )
                .with_path("")
                .with_hint("Send a nova.request/1 document whose top level is an object.")],
            ))
        }
    };

    // The schema id comes first: if it is wrong, nothing else is interpretable.
    match object.get("schema") {
        None => diagnostics.push(
            Diagnostic::new("NOVA1006", "the request is missing the `schema` field")
                .with_path("schema")
                .with_hint("Add `\"schema\": \"nova.request/1\"`."),
        ),
        Some(Value::Str(schema)) => {
            if schema != "nova.request/1" {
                diagnostics.push(
                    Diagnostic::new(
                        "NOVA1010",
                        format!("the schema id `{schema}` is not supported by this instance"),
                    )
                    .with_path("schema")
                    .with_hint("Send a `nova.request/1` document."),
                );
            }
        }
        Some(_) => diagnostics.push(
            Diagnostic::new("NOVA2001", "the `schema` field must be a string")
                .with_path("schema")
                .with_hint("Set `\"schema\": \"nova.request/1\"`."),
        ),
    }

    // Unknown envelope fields are rejected rather than ignored.
    for key in object.keys() {
        if !ENVELOPE_FIELDS.contains(&key.as_str()) {
            diagnostics.push(
                Diagnostic::new(
                    "NOVA1002",
                    format!("`{key}` is not a field of the request envelope"),
                )
                .with_path(key.clone())
                .with_hint("Remove the field, or upgrade the reader."),
            );
        }
    }

    // request_id: present, a string, non-empty.
    match object.get("request_id") {
        None => diagnostics.push(
            Diagnostic::new("NOVA1006", "the request is missing the `request_id` field")
                .with_path("request_id")
                .with_hint("Add the opaque identifier of the request."),
        ),
        Some(Value::Str(id)) => {
            if id.is_empty() {
                diagnostics.push(
                    Diagnostic::new(
                        "NOVA1007",
                        "the `request_id` must not be empty",
                    )
                    .with_path("request_id")
                    .with_hint("Use a non-empty opaque identifier."),
                );
            }
        }
        Some(_) => diagnostics.push(
            Diagnostic::new("NOVA2001", "the `request_id` field must be a string")
                .with_path("request_id")
                .with_hint("Send the request id as a string."),
        ),
    }

    // client: object with string `name` and `version`.
    match object.get("client") {
        None => diagnostics.push(
            Diagnostic::new("NOVA1006", "the request is missing the `client` field")
                .with_path("client")
                .with_hint("Add the `client` object naming the sender."),
        ),
        Some(Value::Object(client)) => {
            for key in ["name", "version"] {
                match client.get(key) {
                    Some(Value::Str(text)) if !text.is_empty() => {}
                    Some(Value::Str(_)) => diagnostics.push(
                        Diagnostic::new(
                            "NOVA1007",
                            format!("the `client.{key}` must not be empty"),
                        )
                        .with_path(format!("client.{key}"))
                        .with_hint(format!("Send the {key} as a non-empty string.")),
                    ),
                    Some(_) => diagnostics.push(
                        Diagnostic::new(
                            "NOVA2001",
                            format!("the `client.{key}` field must be a string"),
                        )
                        .with_path(format!("client.{key}"))
                        .with_hint(format!("Send {key} as a string.")),
                    ),
                    None => diagnostics.push(
                        Diagnostic::new(
                            "NOVA1006",
                            format!("the `client` object is missing the `{key}` field"),
                        )
                        .with_path(format!("client.{key}"))
                        .with_hint(format!("Add `client.{key}`.")),
                    ),
                }
            }
        }
        Some(_) => diagnostics.push(
            Diagnostic::new("NOVA2001", "the `client` field must be an object")
                .with_path("client")
                .with_hint("Send `\"client\": { \"name\": ..., \"version\": ... }`."),
        ),
    }

    // intent: present, a string, a published name.
    match object.get("intent") {
        None => diagnostics.push(
            Diagnostic::new("NOVA1006", "the request is missing the `intent` field")
                .with_path("intent")
                .with_hint("Add the `intent` field."),
        ),
        Some(Value::Str(name)) => {
            if !INTENTS.contains(&name.as_str()) {
                diagnostics.push(
                    Diagnostic::new(
                        "NOVA1003",
                        format!("`{name}` is not a published intent"),
                    )
                    .with_path("intent")
                    .with_hint("Use one of the published intents: describe_model, build_graph, configure_inference, configure_training, run_benchmark, inspect."),
                );
            }
        }
        Some(_) => diagnostics.push(
            Diagnostic::new("NOVA2001", "the `intent` field must be a string")
                .with_path("intent")
                .with_hint("Send one of the published intent names."),
        ),
    }

    // requires: present, an object, carrying the effects array.
    match object.get("requires") {
        None => diagnostics.push(
            Diagnostic::new("NOVA1006", "the request is missing the `requires` field")
                .with_path("requires")
                .with_hint("Add the `requires` object."),
        ),
        Some(Value::Object(requires)) => match requires.get("effects") {
            None => diagnostics.push(
                Diagnostic::new(
                    "NOVA1006",
                    "the `requires` object is missing the `effects` field",
                )
                .with_path("requires.effects")
                .with_hint("Add the `effects` array."),
            ),
            Some(Value::Array(_)) => {}
            Some(_) => diagnostics.push(
                Diagnostic::new(
                    "NOVA2001",
                    "the `requires.effects` field must be an array",
                )
                .with_path("requires.effects")
                .with_hint("Send `\"effects\": [ ... ]`."),
            ),
        },
        Some(_) => diagnostics.push(
            Diagnostic::new("NOVA2001", "the `requires` field must be an object")
                .with_path("requires")
                .with_hint("Send `\"requires\": { \"effects\": [...] }`."),
        ),
    }

    // resources: present, an object, carrying the three declared numbers as
    // integers. Their ranges are stage 2's work.
    match object.get("resources") {
        None => diagnostics.push(
            Diagnostic::new("NOVA1006", "the request is missing the `resources` field")
                .with_path("resources")
                .with_hint("Add the `resources` envelope."),
        ),
        Some(Value::Object(resources)) => {
            for key in ["mem_bytes", "threads", "wall_ms"] {
                match resources.get(key) {
                    Some(Value::Int(_)) => {}
                    Some(_) => diagnostics.push(
                        Diagnostic::new(
                            "NOVA2001",
                            format!("the `resources.{key}` field must be an integer"),
                        )
                        .with_path(format!("resources.{key}"))
                        .with_hint("Send the figure as an integer."),
                    ),
                    None => diagnostics.push(
                        Diagnostic::new(
                            "NOVA1006",
                            format!("the `resources` object is missing the `{key}` field"),
                        )
                        .with_path(format!("resources.{key}"))
                        .with_hint(format!("Add `resources.{key}`.")),
                    ),
                }
            }
        }
        Some(_) => diagnostics.push(
            Diagnostic::new("NOVA2001", "the `resources` field must be an object")
                .with_path("resources")
                .with_hint("Send the `resources` envelope."),
        ),
    }

    // seed: if present, an integer. Its sign is stage 2's work.
    if let Some(seed) = object.get("seed") {
        if !matches!(seed, Value::Int(_)) {
            diagnostics.push(
                Diagnostic::new("NOVA2001", "the `seed` field must be an integer")
                    .with_path("seed")
                    .with_hint("Send the seed as an integer."),
            );
        }
    }

    // payload: present. Its conformance is stage 3's work.
    if object.get("payload").is_none() {
        diagnostics.push(
            Diagnostic::new("NOVA1006", "the request is missing the `payload` field")
                .with_path("payload")
                .with_hint("Add the intent-specific body."),
        );
    }

    if diagnostics.is_empty() {
        Ok(())
    } else {
        Err(ValidationFailure::new(Stage::Envelope, diagnostics))
    }
}
