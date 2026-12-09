//! The `nova.request/1` deserialiser.
//!
//! The parser turns bytes into a [`Request`]. It has three steps, and each
//! step rejects with a registered code:
//!
//! 1. **Decode** the bytes as JSON, using [`nova_canonical`]. A malformed
//!    document is rejected with the lexical code that matches the fault
//!    (`NOVA0101` … `NOVA0109`).
//! 2. **Check the envelope shape** with [`crate::validate_shape`]. A missing
//!    field, a wrong type or an unpublished enumeration value is rejected
//!    with the code that names that condition.
//! 3. **Return** the typed request.
//!
//! # Determinism
//!
//! The same bytes always produce the same request or the same diagnostics in
//! the same order (`STRUCTURED_REQUEST_SCHEMA.md` §5). Nothing here reads a
//! clock, a random source or the environment.
//!
//! # What this parser does not do
//!
//! It does not check the payload against its intent's schema, does not
//! compare the requested effects against a session's grants, does not resolve
//! the resource envelope against a session, and does not build IR. Those are
//! the later stages of the pipeline and the validator's job.

use nova_canonical::{parse_with_limits as parse_json_with_limits, ParseErrorKind, ParseLimits};
use nova_errors::Diagnostic;

use crate::model::Request;
use crate::validate_shape::validate_envelope;

/// The maximum size of a request document, in bytes.
///
/// The same bound the canonical reader applies, and the same order of
/// magnitude as the published `max_request_bytes` constraint of
/// `AGENT_CAPABILITY_DISCOVERY_SPEC.md` §3.5.
pub const MAX_REQUEST_BYTES: usize = 16 * 1024 * 1024;

/// The result of deserialising a request.
pub type ParseOutcome = Result<Request, Vec<Diagnostic>>;

/// Deserialises a `nova.request/1` document from bytes.
pub fn parse_bytes(bytes: &[u8]) -> ParseOutcome {
    let limits = ParseLimits {
        max_bytes: MAX_REQUEST_BYTES,
        ..ParseLimits::default()
    };
    let text = match std::str::from_utf8(bytes) {
        Ok(text) => text,
        Err(_) => {
            return Err(vec![Diagnostic::new(
                "NOVA0101",
                "the request bytes are not valid UTF-8",
            )
            .with_path("")
            .with_hint("Send a UTF-8 encoded JSON document.")]);
        }
    };
    parse_str_with_limits(text, limits)
}

/// Deserialises a `nova.request/1` document from a string.
pub fn parse_str(text: &str) -> ParseOutcome {
    parse_str_with_limits(text, ParseLimits::default())
}

/// Deserialises a `nova.request/1` document with explicit limits.
pub fn parse_str_with_limits(text: &str, limits: ParseLimits) -> ParseOutcome {
    let document = match parse_json_with_limits(text, limits) {
        Ok(document) => document,
        Err(error) => return Err(vec![diagnostic_for_parse_error(&error)]),
    };
    validate_envelope(&document)
}

/// Maps a canonical parse failure onto the registry code that names it.
///
/// The lexical family `NOVA0xxx` publishes one code per condition
/// (`AGENT_ERROR_CODES.md` §2.1), so the reader's failure kinds map onto
/// them one for one.
fn diagnostic_for_parse_error(error: &nova_canonical::ParseError) -> Diagnostic {
    let code = match error.kind() {
        ParseErrorKind::UnexpectedEnd => "NOVA0101",
        ParseErrorKind::UnexpectedToken => "NOVA0102",
        ParseErrorKind::UnterminatedString => "NOVA0103",
        ParseErrorKind::InvalidNumber => "NOVA0104",
        ParseErrorKind::InvalidEscape => "NOVA0105",
        ParseErrorKind::DuplicateKey => "NOVA0106",
        ParseErrorKind::TrailingContent => "NOVA0107",
        ParseErrorKind::DepthLimitExceeded => "NOVA0108",
        ParseErrorKind::InputTooLarge => "NOVA0109",
        ParseErrorKind::InvalidUtf8 => "NOVA0101",
    };
    Diagnostic::new(code, error.message().to_owned())
        .with_path("")
        .with_hint("Send exactly one well-formed JSON document.")
}
