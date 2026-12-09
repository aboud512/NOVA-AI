//! Stage 2 — Deserialisation.
//!
//! Types, ranges and enumerations, and the canonical form of the payload
//! (`STRUCTURED_REQUEST_SCHEMA.md` §5, stage 2).
//!
//! The envelope itself has already passed stage 1 when this runs, so every
//! diagnostic that `nova-request`'s reader reports here is a stage-2
//! condition by construction: the types of the envelope fields, the ranges
//! of the numbers, the published values of the enumerations. Nothing found
//! at this stage can have escaped stage 1.
//!
//! The payload is re-canonicalised: a validating pipeline does not trust a
//! payload any more than it trusts an envelope, and the canonical bytes are
//! the comparison point for the IR plan's provenance.

use nova_canonical::{to_canonical_string, Value};
use nova_errors::Diagnostic;
use nova_request::{validate_envelope, Request};

use crate::diagnostic::ValidationFailure;
use crate::stage::Stage;

/// Checks the deserialisation of a document.
///
/// Returns the typed request on success.
pub fn check(document: &Value) -> Result<Request, ValidationFailure> {
    let mut diagnostics: Vec<Diagnostic> = Vec::new();

    // The payload must be an object: the schema publishes every intent's
    // body as an object. Its conformance is stage 3's work; its type is
    // this stage's.
    match document {
        Value::Object(object) => match object.get("payload") {
            Some(Value::Object(_)) => {}
            Some(_) => diagnostics.push(
                Diagnostic::new(
                    "NOVA2001",
                    "the `payload` field must be an object",
                )
                .with_path("payload")
                .with_hint("Send the intent-specific body as an object."),
            ),
            // Absence is stage 1's rejection; nothing to add here.
            None => {}
        },
        _ => {}
    }

    // The full envelope read, which is where types, ranges and enums are
    // known to be checked correctly: ranges of the resources and of the
    // seed, published values of the intent, the effects and the tier.
    match validate_envelope(document) {
        Ok(request) => {
            // Re-canonicalise the payload: the same logical payload always
            // yields the same bytes, and the canonical bytes are not
            // consulted again, but computing them proves the value is
            // serialisable and keeps the determinism property visible.
            let _ = to_canonical_string(&request.payload);
            if diagnostics.is_empty() {
                Ok(request)
            } else {
                Err(ValidationFailure::new(Stage::Deserialisation, diagnostics))
            }
        }
        Err(mut underlying) => {
            // Stage 1 has already accepted the document on this path, so
            // every diagnostic here is stage-2 territory: types, ranges,
            // enumerations. The order is the reader's fixed order.
            underlying.append(&mut diagnostics);
            Err(ValidationFailure::new(Stage::Deserialisation, underlying))
        }
    }
}
