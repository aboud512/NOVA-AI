//! The `nova.request/1` canonical writer.
//!
//! A request has exactly one canonical encoding
//! (`STRUCTURED_REQUEST_SCHEMA.md` §7). This module produces it, through
//! [`nova_canonical`], so the request's canonical bytes and every other
//! canonical document share one writer and one set of rules.
//!
//! # The canonical form of a request
//!
//! * Object keys are ordered by the ascending byte order of their UTF-8
//!   encoding — the same rule every other canonical document follows.
//! * There is no insignificant whitespace.
//! * The `schema` field is always present and always `nova.request/1`.
//! * A `seed` is written only when the request has one.
//! * `requires.hardware` and `requires.externs` are written only when the
//!   request has them.
//!
//! The result is stable: the same logical request always produces the same
//! bytes, and re-parsing those bytes and writing them again produces the
//! same bytes again.

use nova_canonical::{to_canonical_bytes, to_canonical_string, Object, Value};

use crate::model::{Request, SCHEMA_ID};

/// The canonical bytes of a request.
pub fn to_bytes(request: &Request) -> Vec<u8> {
    to_canonical_bytes(&to_value(request))
}

/// The canonical string of a request.
pub fn to_string(request: &Request) -> String {
    to_canonical_string(&to_value(request))
}

/// The canonical value of a request.
///
/// Exposed so a caller can embed a request in a larger document without
/// re-implementing the encoding.
pub fn to_value(request: &Request) -> Value {
    let mut envelope = Object::new();

    envelope.insert("schema", Value::string(SCHEMA_ID));
    envelope.insert("request_id", Value::string(request.request_id.clone()));

    let mut client = Object::new();
    client.insert("name", Value::string(request.client.name.clone()));
    client.insert("version", Value::string(request.client.version.clone()));
    envelope.insert("client", Value::Object(client));

    envelope.insert("intent", Value::string(request.intent.as_str()));

    let mut requires = Object::new();
    requires.insert(
        "effects",
        Value::Array(
            request
                .requires
                .effects
                .iter()
                .map(|effect| Value::string(effect.as_str()))
                .collect(),
        ),
    );
    if let Some(hardware) = &request.requires.hardware {
        let mut hardware_object = Object::new();
        hardware_object.insert("min_tier", Value::string(hardware.min_tier.as_str()));
        requires.insert("hardware", Value::Object(hardware_object));
    }
    if !request.requires.externs.is_empty() {
        requires.insert(
            "externs",
            Value::Array(
                request
                    .requires
                    .externs
                    .iter()
                    .map(|id| Value::string(id.clone()))
                    .collect(),
            ),
        );
    }
    envelope.insert("requires", Value::Object(requires));

    let mut resources = Object::new();
    resources.insert("mem_bytes", Value::Int(request.resources.mem_bytes as i64));
    resources.insert("threads", Value::Int(request.resources.threads as i64));
    resources.insert("wall_ms", Value::Int(request.resources.wall_ms as i64));
    envelope.insert("resources", Value::Object(resources));

    if let Some(seed) = request.seed {
        envelope.insert("seed", Value::Int(seed as i64));
    }

    envelope.insert("payload", request.payload.clone());

    Value::Object(envelope)
}
