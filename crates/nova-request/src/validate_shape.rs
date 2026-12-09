//! Envelope-shape validation for `nova.request/1`.
//!
//! This module checks the **shape** of a request: that the envelope fields
//! are present, that their types are right, and that the enumerations they
//! carry name published values. It is deliberately *not* the validator.
//!
//! # What is checked here, and what is not
//!
//! Checked here (the envelope, `STRUCTURED_REQUEST_SCHEMA.md` §2):
//!
//! * the schema id is the one this reader implements;
//! * every required envelope field is present;
//! * every field has the type the schema gives it;
//! * `intent` names one of the six published intents;
//! * `requires.effects` names published effects;
//! * `requires.hardware.min_tier` names a published tier;
//! * the resource envelope's numbers are in range.
//!
//! **Not** checked here — these belong to later stages of the pipeline in
//! `STRUCTURED_REQUEST_SCHEMA.md` §5, and to the validator (`nova-validate`,
//! W6):
//!
//! * whether the payload conforms to its intent's schema (stage 3);
//! * whether the requested effects are granted by the session (stage 4);
//! * whether the resources fit the session envelope (stage 5);
//! * operand types, shape inference and broadcasting (stage 6).
//!
//! # Every rejection carries a registered code
//!
//! Each rejection below names a code from `AGENT_ERROR_CODES.md`, and the
//! severity and the stage come from the registry rather than from the call
//! site. A client can therefore branch on the code alone.

use nova_canonical::Value;
use nova_errors::Diagnostic;
use nova_types::{Effect, Tier};

use crate::model::{Client, HardwareRequirement, Intent, Requires, Request, Resources, SCHEMA_ID};

/// The envelope field names this reader accepts.
///
/// The list is closed: an unknown field is a rejection, not a silent pass
/// (`STRUCTURED_REQUEST_SCHEMA.md` §1.1 R4).
pub const ENVELOPE_FIELDS: [&str; 9] = [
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

/// Validates the envelope shape of a decoded request.
///
/// Returns the parsed request, or every diagnostic found in the envelope.
/// The diagnostics are ordered by the position of the field in the envelope,
/// so the same document always produces the same diagnostics in the same
/// order (`STRUCTURED_REQUEST_SCHEMA.md` §6).
pub fn validate_envelope(document: &Value) -> Result<Request, Vec<Diagnostic>> {
    let mut diagnostics: Vec<Diagnostic> = Vec::new();

    let object = match document {
        Value::Object(object) => object,
        _ => {
            return Err(vec![Diagnostic::new(
                "NOVA2001",
                "the request document must be a JSON object",
            )
            .with_path("")
            .with_hint("Send a nova.request/1 document whose top level is an object.")]);
        }
    };

    // The schema id comes first: if it is wrong, nothing else is interpretable.
    match object.get("schema") {
        None => {
            diagnostics.push(
                Diagnostic::new("NOVA1006", "the request is missing the `schema` field")
                    .with_path("schema")
                    .with_hint("Add `\"schema\": \"nova.request/1\"`."),
            );
        }
        Some(Value::Str(schema)) => {
            if schema != SCHEMA_ID {
                diagnostics.push(
                    Diagnostic::new(
                        "NOVA1010",
                        format!(
                            "the schema id `{}` is not supported by this reader",
                            schema
                        ),
                    )
                    .with_path("schema")
                    .with_hint(format!("Send a `{}` document.", SCHEMA_ID)),
                );
            }
        }
        Some(_) => {
            diagnostics.push(
                Diagnostic::new(
                    "NOVA2001",
                    "the `schema` field must be a string",
                )
                .with_path("schema")
                .with_hint(format!("Set `\"schema\": \"{}\"`.", SCHEMA_ID)),
            );
        }
    }

    // Unknown envelope fields are rejected rather than ignored.
    for key in object.keys() {
        if !ENVELOPE_FIELDS.contains(&key.as_str()) {
            diagnostics.push(
                Diagnostic::new(
                    "NOVA1002",
                    format!("`{}` is not a field of the request envelope", key),
                )
                .with_path(key.clone())
                .with_hint("Remove the field, or upgrade the reader."),
            );
        }
    }

    let request_id = match required_string(object, "request_id", &mut diagnostics) {
        Some(value) => value,
        None => String::new(),
    };

    let client = match object.get("client") {
        Some(Value::Object(client)) => {
            let name = match required_string(client, "name", &mut diagnostics) {
                Some(value) => value,
                None => String::new(),
            };
            let version = match required_string(client, "version", &mut diagnostics) {
                Some(value) => value,
                None => String::new(),
            };
            Client { name, version }
        }
        Some(_) => {
            diagnostics.push(
                Diagnostic::new("NOVA2001", "the `client` field must be an object")
                    .with_path("client")
                    .with_hint("Send `\"client\": { \"name\": ..., \"version\": ... }`."),
            );
            Client {
                name: String::new(),
                version: String::new(),
            }
        }
        None => {
            diagnostics.push(
                Diagnostic::new("NOVA1006", "the request is missing the `client` field")
                    .with_path("client")
                    .with_hint("Add the `client` object naming the sender."),
            );
            Client {
                name: String::new(),
                version: String::new(),
            }
        }
    };

    let intent = match object.get("intent") {
        Some(Value::Str(name)) => match Intent::parse(name) {
            Some(intent) => intent,
            None => {
                diagnostics.push(
                    Diagnostic::new(
                        "NOVA1003",
                        format!("`{}` is not a published intent", name),
                    )
                    .with_path("intent")
                    .with_hint("Use one of the published intents."),
                );
                Intent::DescribeModel
            }
        },
        Some(_) => {
            diagnostics.push(
                Diagnostic::new("NOVA2001", "the `intent` field must be a string")
                    .with_path("intent")
                    .with_hint("Send one of the published intent names."),
            );
            Intent::DescribeModel
        }
        None => {
            diagnostics.push(
                Diagnostic::new("NOVA1006", "the request is missing the `intent` field")
                    .with_path("intent")
                    .with_hint("Add the `intent` field."),
            );
            Intent::DescribeModel
        }
    };

    let requires = match object.get("requires") {
        Some(Value::Object(requires)) => parse_requires(requires, &mut diagnostics),
        Some(_) => {
            diagnostics.push(
                Diagnostic::new("NOVA2001", "the `requires` field must be an object")
                    .with_path("requires")
                    .with_hint("Send `\"requires\": { \"effects\": [...] }`."),
            );
            Requires {
                effects: Vec::new(),
                hardware: None,
                externs: Vec::new(),
            }
        }
        None => {
            diagnostics.push(
                Diagnostic::new("NOVA1006", "the request is missing the `requires` field")
                    .with_path("requires")
                    .with_hint("Add the `requires` object."),
            );
            Requires {
                effects: Vec::new(),
                hardware: None,
                externs: Vec::new(),
            }
        }
    };

    let resources = match object.get("resources") {
        Some(Value::Object(resources)) => parse_resources(resources, &mut diagnostics),
        Some(_) => {
            diagnostics.push(
                Diagnostic::new("NOVA2001", "the `resources` field must be an object")
                    .with_path("resources")
                    .with_hint("Send the `resources` envelope."),
            );
            Resources {
                mem_bytes: 0,
                threads: 0,
                wall_ms: 0,
            }
        }
        None => {
            diagnostics.push(
                Diagnostic::new("NOVA1006", "the request is missing the `resources` field")
                    .with_path("resources")
                    .with_hint("Add the `resources` envelope."),
            );
            Resources {
                mem_bytes: 0,
                threads: 0,
                wall_ms: 0,
            }
        }
    };

    let seed = match object.get("seed") {
        Some(Value::Int(seed)) => {
            if *seed < 0 {
                diagnostics.push(
                    Diagnostic::new("NOVA2002", "the `seed` must not be negative")
                        .with_path("seed")
                        .with_hint("Send a non-negative seed."),
                );
                None
            } else {
                Some(*seed as u64)
            }
        }
        Some(Value::Float(_)) => {
            diagnostics.push(
                Diagnostic::new("NOVA2001", "the `seed` field must be an integer")
                    .with_path("seed")
                    .with_hint("Send the seed as an integer."),
            );
            None
        }
        Some(_) => {
            diagnostics.push(
                Diagnostic::new("NOVA2001", "the `seed` field must be an integer")
                    .with_path("seed")
                    .with_hint("Send the seed as an integer."),
            );
            None
        }
        None => None,
    };

    let payload = match object.get("payload") {
        Some(payload) => payload.clone(),
        None => {
            diagnostics.push(
                Diagnostic::new("NOVA1006", "the request is missing the `payload` field")
                    .with_path("payload")
                    .with_hint("Add the intent-specific body."),
            );
            Value::Object(Default::default())
        }
    };

    if !diagnostics.is_empty() {
        return Err(diagnostics);
    }

    Ok(Request {
        request_id,
        client,
        intent,
        requires,
        resources,
        seed,
        payload,
    })
}

/// Reads a required string field, recording a diagnostic when it is absent
/// or of the wrong type.
fn required_string(
    object: &nova_canonical::Object,
    key: &str,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<String> {
    match object.get(key) {
        Some(Value::Str(text)) => Some(text.clone()),
        Some(_) => {
            diagnostics.push(
                Diagnostic::new(
                    "NOVA2001",
                    format!("the `{}` field must be a string", key),
                )
                .with_path(key.to_owned())
                .with_hint(format!("Send `{}` as a string.", key)),
            );
            None
        }
        None => {
            diagnostics.push(
                Diagnostic::new(
                    "NOVA1006",
                    format!("the request is missing the `{}` field", key),
                )
                .with_path(key.to_owned())
                .with_hint(format!("Add the `{}` field.", key)),
            );
            None
        }
    }
}

/// Parses the `requires` object.
fn parse_requires(
    requires: &nova_canonical::Object,
    diagnostics: &mut Vec<Diagnostic>,
) -> Requires {
    let mut effects = Vec::new();
    match requires.get("effects") {
        Some(Value::Array(items)) => {
            for (index, item) in items.iter().enumerate() {
                match item {
                    Value::Str(name) => match Effect::parse(name) {
                        Some(effect) => effects.push(effect),
                        None => diagnostics.push(
                            Diagnostic::new(
                                "NOVA1003",
                                format!("`{}` is not a published effect", name),
                            )
                            .with_path(format!("requires.effects[{}]", index))
                            .with_hint("Use one of the published effect names."),
                        ),
                    },
                    _ => diagnostics.push(
                        Diagnostic::new(
                            "NOVA2001",
                            "each entry of `requires.effects` must be a string",
                        )
                        .with_path(format!("requires.effects[{}]", index))
                        .with_hint("Send effect names as strings."),
                    ),
                }
            }
        }
        Some(_) => {
            diagnostics.push(
                Diagnostic::new("NOVA2001", "the `requires.effects` field must be an array")
                    .with_path("requires.effects")
                    .with_hint("Send `\"effects\": [ ... ]`."),
            );
        }
        None => {
            diagnostics.push(
                Diagnostic::new(
                    "NOVA1006",
                    "the request is missing the `requires.effects` field",
                )
                .with_path("requires.effects")
                .with_hint("Add the `effects` array."),
            );
        }
    }

    let hardware = match requires.get("hardware") {
        Some(Value::Object(hardware)) => match hardware.get("min_tier") {
            Some(Value::Str(tier)) => match Tier::parse(tier) {
                Some(tier) => Some(HardwareRequirement { min_tier: tier }),
                None => {
                    diagnostics.push(
                        Diagnostic::new(
                            "NOVA1003",
                            format!("`{}` is not a published execution tier", tier),
                        )
                        .with_path("requires.hardware.min_tier")
                        .with_hint("Use one of the published tier names."),
                    );
                    None
                }
            },
            Some(_) => {
                diagnostics.push(
                    Diagnostic::new(
                        "NOVA2001",
                        "the `requires.hardware.min_tier` field must be a string",
                    )
                    .with_path("requires.hardware.min_tier")
                    .with_hint("Send the tier name as a string."),
                );
                None
            }
            None => None,
        },
        Some(_) => {
            diagnostics.push(
                Diagnostic::new(
                    "NOVA2001",
                    "the `requires.hardware` field must be an object",
                )
                .with_path("requires.hardware")
                .with_hint("Send `\"hardware\": { \"min_tier\": ... }`."),
            );
            None
        }
        None => None,
    };

    let mut externs = Vec::new();
    match requires.get("externs") {
        Some(Value::Array(items)) => {
            for (index, item) in items.iter().enumerate() {
                match item {
                    Value::Str(id) => externs.push(id.clone()),
                    _ => diagnostics.push(
                        Diagnostic::new(
                            "NOVA2001",
                            "each entry of `requires.externs` must be a string",
                        )
                        .with_path(format!("requires.externs[{}]", index))
                        .with_hint("Send artefact identifiers as strings."),
                    ),
                }
            }
        }
        Some(_) => {
            diagnostics.push(
                Diagnostic::new(
                    "NOVA2001",
                    "the `requires.externs` field must be an array",
                )
                .with_path("requires.externs")
                .with_hint("Send `\"externs\": [ ... ]`."),
            );
        }
        None => {}
    }

    Requires {
        effects,
        hardware,
        externs,
    }
}

/// Parses the `resources` envelope.
fn parse_resources(
    resources: &nova_canonical::Object,
    diagnostics: &mut Vec<Diagnostic>,
) -> Resources {
    let mem_bytes = required_u64(resources, "mem_bytes", diagnostics);
    let threads = required_u32(resources, "threads", diagnostics);
    let wall_ms = required_u64(resources, "wall_ms", diagnostics);
    Resources {
        mem_bytes,
        threads,
        wall_ms,
    }
}

/// Reads a required non-negative integer field.
fn required_u64(
    object: &nova_canonical::Object,
    key: &str,
    diagnostics: &mut Vec<Diagnostic>,
) -> u64 {
    match object.get(key) {
        Some(Value::Int(value)) if *value >= 0 => *value as u64,
        Some(Value::Int(_)) => {
            diagnostics.push(
                Diagnostic::new(
                    "NOVA2002",
                    format!("the `{}` field must not be negative", key),
                )
                .with_path(key.to_owned())
                .with_hint("Send a non-negative integer."),
            );
            0
        }
        Some(_) => {
            diagnostics.push(
                Diagnostic::new(
                    "NOVA2001",
                    format!("the `{}` field must be an integer", key),
                )
                .with_path(key.to_owned())
                .with_hint("Send an integer."),
            );
            0
        }
        None => {
            diagnostics.push(
                Diagnostic::new(
                    "NOVA1006",
                    format!("the request is missing the `resources.{}` field", key),
                )
                .with_path(format!("resources.{}", key))
                .with_hint(format!("Add the `{}` field.", key)),
            );
            0
        }
    }
}

/// Reads a required non-negative integer field that fits in 32 bits.
fn required_u32(
    object: &nova_canonical::Object,
    key: &str,
    diagnostics: &mut Vec<Diagnostic>,
) -> u32 {
    match object.get(key) {
        Some(Value::Int(value)) if *value >= 0 && *value <= u32::MAX as i64 => *value as u32,
        Some(Value::Int(_)) => {
            diagnostics.push(
                Diagnostic::new(
                    "NOVA2002",
                    format!("the `{}` field is out of range", key),
                )
                .with_path(key.to_owned())
                .with_hint("Send an integer within the supported range."),
            );
            0
        }
        Some(_) => {
            diagnostics.push(
                Diagnostic::new(
                    "NOVA2001",
                    format!("the `{}` field must be an integer", key),
                )
                .with_path(key.to_owned())
                .with_hint("Send an integer."),
            );
            0
        }
        None => {
            diagnostics.push(
                Diagnostic::new(
                    "NOVA1006",
                    format!("the request is missing the `resources.{}` field", key),
                )
                .with_path(format!("resources.{}", key))
                .with_hint(format!("Add the `{}` field.", key)),
            );
            0
        }
    }
}
