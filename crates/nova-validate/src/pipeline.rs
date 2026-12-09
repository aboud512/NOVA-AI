//! The pipeline: eight stages, in the fixed order of
//! `STRUCTURED_REQUEST_SCHEMA.md` §5.
//!
//! The stages run in order and the pipeline returns at the **first** stage
//! that rejects, carrying that stage's full diagnostic set. A request that
//! fails stage 3 is never lowered, never admitted and never charged.
//!
//! Validation is deterministic: the same request against the same catalogue
//! produces the same diagnostics in the same order, and the same plan
//! bytes.

use nova_canonical::Value;
use nova_errors::Diagnostic;
use nova_request::MAX_REQUEST_BYTES;
use nova_session::{Grants, ResourceEnvelope};

use crate::diagnostic::ValidationFailure;
use crate::ir_plan::IrPlan;
use crate::stage::Stage;
use crate::{stage1_envelope, stage2_deserialisation, stage3_schema, stage4_capability, stage5_resource, stage6_type_shape, stage7_ir_plan, stage8_emission};

/// Validates a request document against the session's grants and envelope.
///
/// On success returns the [`IrPlan`] — the provenance-bearing plan of the
/// request, emitted canonically. On failure returns the earliest failing
/// stage and its diagnostics.
pub fn validate(
    document: &Value,
    grants: &Grants,
    envelope: &ResourceEnvelope,
) -> Result<IrPlan, ValidationFailure> {
    // 1. Envelope — the schema id, the required fields, the shape of the
    //    identifiers.
    stage1_envelope::check(document)?;

    // 2. Deserialisation — the types, the ranges, the enumerations.
    let request = stage2_deserialisation::check(document)?;

    // 3. Schema — the payload against the intent's schema.
    stage3_schema::check(&request)?;

    // 4. Capability — the grants against the declared effects and the
    //    catalogue operations of the plan.
    let _effects = stage4_capability::check(&request, grants)?;

    // 5. Resource — the declared envelope against the session's.
    stage5_resource::check(&request, envelope)?;

    // 6. Type / shape — the lattice and the graph semantics.
    stage6_type_shape::check(&request)?;

    // 7. IR construction — the plan: region legality, bounds, provenance.
    let plan = stage7_ir_plan::build(&request)?;

    // 8. Emission — the canonical serialisation of the plan.
    let _bytes = stage8_emission::emit(&plan);

    Ok(plan)
}

/// Validates a request from its raw bytes.
///
/// The bytes are decoded with the request's limits; a decode failure is a
/// stage-2 rejection (`NOVA0xxx`, the deserialisation family). Any
/// subsequent stage behaves exactly as [`validate`].
pub fn validate_bytes(
    bytes: &[u8],
    grants: &Grants,
    envelope: &ResourceEnvelope,
) -> Result<IrPlan, ValidationFailure> {
    if bytes.len() > MAX_REQUEST_BYTES {
        return Err(ValidationFailure::new(
            Stage::Deserialisation,
            vec![Diagnostic::new(
                "NOVA0109",
                format!(
                    "the request exceeds the maximum accepted size of {MAX_REQUEST_BYTES} bytes"
                ),
            )
            .with_path("")
            .with_hint("Split the work into several requests.")],
        ));
    }

    let text = match std::str::from_utf8(bytes) {
        Ok(text) => text,
        Err(_) => {
            return Err(ValidationFailure::new(
                Stage::Deserialisation,
                vec![Diagnostic::new("NOVA0101", "the request bytes are not UTF-8")
                    .with_path("")
                    .with_hint("Send the request as UTF-8 canonical JSON.")],
            ))
        }
    };

    let document = nova_canonical::parse(text).map_err(|error| {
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
        ValidationFailure::new(
            Stage::Deserialisation,
            vec![Diagnostic::new(code, error.message().to_owned())
                .with_path("")
                .with_hint("Re-serialise from the canonical form.")],
        )
    })?;

    validate(&document, grants, envelope)
}
