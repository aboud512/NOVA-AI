//! The frame codec: length-bounded NDJSON request/response frames.
//!
//! The wire format is the one `NOVA_AGENT_INTERFACE_SPEC.md` §2.2 shows —
//! one JSON document per line, request and response:
//!
//! ```text
//! → {"method": "nova.submit", "params": { ... }, "id": 1}
//! ← {"result": { ... }, "id": 1}
//! ← {"error":  { ... }, "id": 1}
//! ```
//!
//! Frames are **length-bounded** by the published `max_request_bytes`
//! constraint (16 MiB), are parsed with a depth cap, and duplicate keys
//! are rejected at the parser. A frame that cannot be decoded, is not an
//! object, or carries an id this connection has already seen is rejected
//! with a registered code; no frame is ever partially applied, and no
//! frame is ever silently accepted.
//!
//! # Registered codes used here
//!
//! * size limit exceeded → `NOVA0109` (`size_limit_exceeded`);
//! * depth limit exceeded → `NOVA0108` (`depth_limit_exceeded`);
//! * a duplicate JSON key → `NOVA0106` (`duplicate_key`);
//! * undecodable bytes → `NOVA0101` (`malformed_document`);
//! * a token where the grammar does not allow it → `NOVA0102` (`unexpected_token`);
//! * missing required field → `NOVA1006` (`missing_field`);
//! * a non-object document → `NOVA2001` (`type_mismatch`);
//! * unknown field → `NOVA1002` (`unknown_field`);
//! * empty id → `NOVA1007` (`invalid_identifier`);
//! * non-increasing numeric id on a connection → `NOVA2002` (`value_out_of_range`);
//! * a re-used id on a connection → `NOVA0106` (`duplicate_key`), the id is the
//!   connection-scoped key of the request;
//! * unknown method → `NOVA1001` (`unknown_operation`).
//!
//! Nothing in this module reads a clock or a random source, and no frame
//! ever fabricates a timestamp.

use std::collections::HashSet;

use nova_canonical::{parse_with_limits, Value};
use nova_capabilities::constraints::MAX_REQUEST_BYTES;
use nova_errors::Diagnostic;

/// The parser limits, from the published constraint.
pub const PARSE_LIMITS: nova_canonical::ParseLimits = nova_canonical::ParseLimits {
    max_depth: 64,
    max_bytes: MAX_REQUEST_BYTES,
};

/// The connection-scoped identifier of a frame.
///
/// A number is a non-negative integer; ordered strictly
/// increasing within a connection. A string is an opaque
/// non-empty identifier; it is still connection-scoped and must not
/// repeat.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum FrameId {
    /// A numeric id; strictly increasing within a connection.
    Number(u64),
    /// An opaque textual id.
    Text(String),
}

impl FrameId {
    /// The id as a canonical value, for echoing in responses.
    pub fn to_value(&self) -> Value {
        match self {
            FrameId::Number(n) => Value::Int(*n as i64),
            FrameId::Text(text) => Value::string(text.clone()),
        }
    }

    /// Renders the id for diagnostics and connection bookkeeping.
    pub fn to_canonical_string(&self) -> String {
        match self {
            FrameId::Number(n) => n.to_string(),
            FrameId::Text(text) => text.clone(),
        }
    }
}

/// A decoded inbound frame.
#[derive(Debug, Clone, PartialEq)]
pub struct RequestFrame {
    /// The method name, exactly as written.
    pub method: String,
    /// The frame's id.
    pub id: FrameId,
    /// The params value; `null` when absent.
    pub params: Value,
}

/// Parses the bytes of one frame line into a frame.
///
/// Size and depth limits reject with `NOVA0109`/`NOVA0108`; the frame
/// must be an object with `method` and `id`; unknown keys are rejected
/// with `NOVA1002`. Connection-level invariants (duplicate ids, numeric
/// order) are checked by [`ConnectionState`], not here.
pub fn parse_request_frame(line: &[u8]) -> Result<RequestFrame, Vec<Diagnostic>> {
    if line.len() > MAX_REQUEST_BYTES {
        return Err(vec![Diagnostic::new(
            "NOVA0109",
            format!(
                "the frame exceeds the maximum accepted size of {MAX_REQUEST_BYTES} bytes"
            ),
        )
        .with_path("")
        .with_hint("Split the request, or reduce the document.")]);
    }

    let text = match std::str::from_utf8(line) {
        Ok(text) => text,
        Err(_) => {
            return Err(vec![Diagnostic::new("NOVA0101", "the frame bytes are not UTF-8")
                .with_path("")
                .with_hint("Send the frame as UTF-8 canonical JSON.")])
        }
    };

    let document = parse_with_limits(text, PARSE_LIMITS).map_err(|error| {
        let code = match error.kind() {
            nova_canonical::ParseErrorKind::UnexpectedEnd => "NOVA0101",
            nova_canonical::ParseErrorKind::UnexpectedToken => "NOVA0102",
            nova_canonical::ParseErrorKind::InvalidNumber => "NOVA0104",
            nova_canonical::ParseErrorKind::UnterminatedString => "NOVA0103",
            nova_canonical::ParseErrorKind::InvalidEscape => "NOVA0105",
            nova_canonical::ParseErrorKind::DuplicateKey => "NOVA0106",
            nova_canonical::ParseErrorKind::TrailingContent => "NOVA0107",
            nova_canonical::ParseErrorKind::DepthLimitExceeded => "NOVA0108",
            nova_canonical::ParseErrorKind::InputTooLarge => "NOVA0109",
            nova_canonical::ParseErrorKind::InvalidUtf8 => "NOVA0101",
        };
        vec![Diagnostic::new(code, error.message().to_owned())
            .with_path("")
            .with_hint("Re-serialise the frame from the canonical form.")]
    })?;

    frame_of(document)
}

/// Decodes the frame value of a parsed document.
fn frame_of(document: Value) -> Result<RequestFrame, Vec<Diagnostic>> {
    let object = match &document {
        Value::Object(object) => object,
        _ => {
            return Err(vec![Diagnostic::new(
                "NOVA2001",
                "the frame must be a JSON object",
            )
            .with_path("")
            .with_hint("Send `{ \"method\": ..., \"params\": ..., \"id\": ... }`.")])
        }
    };

    for key in object.keys() {
        if !matches!(key.as_str(), "method" | "params" | "id") {
            return Err(vec![Diagnostic::new(
                "NOVA1002",
                format!("`{key}` is not a field of a frame"),
            )
            .with_path(key.clone())
            .with_hint("Remove the field; a frame carries `method`, `params` and `id`.")]);
        }
    }

    let mut diagnostics = Vec::new();

    let method = match object.get("method") {
        Some(Value::Str(name)) if !name.is_empty() => name.clone(),
        Some(Value::Str(_)) => {
            diagnostics.push(
                Diagnostic::new("NOVA1007", "the `method` must not be empty")
                    .with_path("method")
                    .with_hint("Use one of the published method names."),
            );
            String::new()
        }
        Some(_) => {
            diagnostics.push(
                Diagnostic::new("NOVA2001", "the `method` field must be a string")
                    .with_path("method")
                    .with_hint("Send the method name as a string."),
            );
            String::new()
        }
        None => {
            diagnostics.push(
                Diagnostic::new("NOVA1006", "the frame is missing the `method` field")
                    .with_path("method")
                    .with_hint("Add `\"method\": \"nova.submit\"` (or a published method)."),
            );
            String::new()
        }
    };

    let id = match object.get("id") {
        Some(Value::Int(n)) if *n >= 0 => Some(FrameId::Number(*n as u64)),
        Some(Value::Int(_)) => {
            diagnostics.push(
                Diagnostic::new("NOVA2002", "the frame `id` must not be negative")
                    .with_path("id")
                    .with_hint("Use a non-negative integer or a non-empty string."),
            );
            None
        }
        Some(Value::Str(text)) if !text.is_empty() => Some(FrameId::Text(text.clone())),
        Some(Value::Str(_)) => {
            diagnostics.push(
                Diagnostic::new("NOVA1007", "the frame `id` must not be empty")
                    .with_path("id")
                    .with_hint("Use a non-negative integer or a non-empty string."),
            );
            None
        }
        Some(_) => {
            diagnostics.push(
                Diagnostic::new(
                    "NOVA2001",
                    "the frame `id` field must be an integer or a string",
                )
                .with_path("id")
                .with_hint("Use a non-negative integer or a non-empty string."),
            );
            None
        }
        None => {
            diagnostics.push(
                Diagnostic::new("NOVA1006", "the frame is missing the `id` field")
                    .with_path("id")
                    .with_hint("Add the id the client will recognise in the response."),
            );
            None
        }
    };

    let params = object.get("params").cloned().unwrap_or(Value::Null);

    if !diagnostics.is_empty() {
        return Err(diagnostics);
    }
    Ok(RequestFrame {
        method,
        id: id.expect("id is present when no diagnostic was recorded"),
        params,
    })
}

/// The connection-scoped state that enforces duplicate and order rules.
///
/// A frame's id is the connection-scoped key of the request: it may not
/// be absent, empty, repeated, or — for numeric ids — non-increasing.
#[derive(Debug, Default)]
pub struct ConnectionState {
    seen: HashSet<FrameId>,
    last_number: u64,
}

impl ConnectionState {
    /// A fresh connection state.
    pub fn new() -> ConnectionState {
        ConnectionState::default()
    }

    /// Validates the id against the connection's history.
    pub fn admit(&mut self, id: &FrameId) -> Result<(), Diagnostic> {
        if self.seen.contains(id) {
            return Err(Diagnostic::new(
                "NOVA0106",
                format!(
                    "the id `{}` was already used on this connection; a duplicate id is rejected",
                    id.to_canonical_string()
                ),
            )
            .with_path("id")
            .with_hint("Mint a fresh id for every request on a connection."));
        }
        match id {
            FrameId::Number(n) => {
                if *n <= self.last_number {
                    return Err(Diagnostic::new(
                        "NOVA2002",
                        format!(
                            "the numeric id `{n}` does not increase on this connection; the last id was {}",
                            self.last_number
                        ),
                    )
                    .with_path("id")
                    .with_hint("Mint strictly increasing numeric ids on a connection."));
                }
                self.last_number = *n;
            }
            FrameId::Text(_) => {}
        }
        self.seen.insert(id.clone());
        Ok(())
    }
}

/// Renders a success response frame.
pub fn ok_response(id: &FrameId, result: Value) -> Value {
    Value::object([
        ("result".to_owned(), result),
        ("id".to_owned(), id.to_value()),
    ])
}

/// Renders an error response frame.
///
/// `id` is `null` when the frame's id could not be established at all;
/// the marker `nova-ipc` in the error document's `request_id` means the
/// failure belongs to the connection, not to a request — no request id is
/// fabricated for it.
pub fn err_response(id: Option<&FrameId>, error: Value) -> Value {
    Value::object([
        ("error".to_owned(), error),
        (
            "id".to_owned(),
            match id {
                Some(id) => id.to_value(),
                None => Value::Null,
            },
        ),
    ])
}
