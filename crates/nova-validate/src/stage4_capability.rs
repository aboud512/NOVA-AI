//! Stage 4 — Capability.
//!
//! The session's grants against the request's declared needs
//! (`STRUCTURED_REQUEST_SCHEMA.md` §5, stage 4):
//!
//! * every effect the request declares in `requires.effects` must be
//!   granted to the session — an ungranted effect is refused with the
//!   precise code of its family (`NOVA3004` for `unsafe`, `NOVA3005` for
//!   `net`, `NOVA3002` otherwise);
//! * every effect a catalogue operation of the plan requires must be
//!   granted to the session — the catalogue's own effect set is the
//!   authority (`describe_model` requires `pure`; `configure_inference`
//!   requires `mem` and `fs`; …), whichever subset the request declared.
//!
//! The diagnostics are produced in a fixed order: the declared-effects
//! refusals first, in `Effect::ALL` order, then the catalogue-effects
//! refusals, per operation in plan order and per effect in the catalogue's
//! declaration order.

use std::collections::BTreeSet;

use nova_errors::Diagnostic;
use nova_request::Request;
use nova_session::Grants;
use nova_types::Effect;

use crate::diagnostic::ValidationFailure;
use crate::stage::Stage;

use super::stage3_schema::intent_operation_paths;

/// The summary of the effect sets a validation run established.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectSummary {
    /// The effects the request declared, sorted; names from the published
    /// effect set.
    pub declared: BTreeSet<String>,
    /// The effects the catalogue operations of the plan require, sorted;
    /// names from the published effect set.
    pub required: BTreeSet<String>,
}

/// The code for a missing effect, by family.
fn code_for_missing(effect: Effect) -> &'static str {
    match effect {
        Effect::Unsafe => "NOVA3004",
        Effect::Net => "NOVA3005",
        _ => "NOVA3002",
    }
}

/// Checks the grants against the declared effects and the catalogue.
pub fn check(request: &Request, grants: &Grants) -> Result<EffectSummary, ValidationFailure> {
    let mut diagnostics: Vec<Diagnostic> = Vec::new();

    // 1. The declared effects, in the published effect order.
    let granted: BTreeSet<Effect> = grants.effects().iter().copied().collect();
    let missing: Vec<Effect> = Effect::ALL
        .iter()
        .copied()
        .filter(|effect| !grants.allows(*effect) && request.requires.effects.contains(effect))
        .collect();
    for effect in missing {
        let index = request
            .requires
            .effects
            .iter()
            .position(|candidate| *candidate == effect)
            .unwrap_or(0);
        diagnostics.push(
            Diagnostic::new(
                code_for_missing(effect),
                format!(
                    "the request requires the effect `{}`, which the session does not hold",
                    effect.as_str()
                ),
            )
            .with_path(format!("requires.effects[{index}]"))
            .with_hint(
                "Request a session grant for the effect, or remove the requirement.".to_owned(),
            )
            .with_context(
                "required",
                nova_canonical::Value::string(effect.as_str()),
            )
            .with_context(
                "granted",
                nova_canonical::Value::Array(
                    granted.iter().map(|granted| nova_canonical::Value::string(granted.as_str())).collect(),
                ),
            ),
        );
    }

    // 2. The catalogue operations of the plan: their own required effects
    //    must also be granted, whatever the request declared.
    let operations = intent_operation_paths(request);
    for (operation, path) in &operations {
        for effect in operation.effects {
            if grants.allows(*effect) {
                continue;
            }
            diagnostics.push(
                Diagnostic::new(
                    code_for_missing(*effect),
                    format!(
                        "the operation `{}` requires the effect `{}`, which the session does not hold",
                        operation.id,
                        effect.as_str()
                    ),
                )
                .with_path(path.clone())
                .with_hint(
                    "Request a session grant for the effect the operation needs.".to_owned(),
                )
                .with_context(
                    "op",
                    nova_canonical::Value::string(operation.id),
                )
                .with_context(
                    "required",
                    nova_canonical::Value::string(effect.as_str()),
                )
                .with_context(
                    "granted",
                    nova_canonical::Value::Array(
                        granted
                            .iter()
                            .map(|granted| nova_canonical::Value::string(granted.as_str()))
                            .collect(),
                    ),
                ),
            );
        }
    }

    // A checkpoint path inside the training configuration needs the `fs`
    // effect declared in the request, per `STRUCTURED_REQUEST_SCHEMA.md`
    // §4.4.
    if request.intent == nova_request::Intent::ConfigureTraining {
        let has_checkpoint_path = request
            .payload
            .get("training")
            .and_then(|training| training.get("checkpoint"))
            .and_then(|checkpoint| checkpoint.get("path"))
            .is_some();
        if has_checkpoint_path && !request.requires.effects.contains(&Effect::Fs) {
            diagnostics.push(
                Diagnostic::new(
                    "NOVA3003",
                    "the training configuration declares a checkpoint path, which requires the `fs` effect, but the request does not declare it",
                )
                .with_path("payload.training.checkpoint.path")
                .with_hint("Declare the `fs` effect in the request, or remove the checkpoint path.".to_owned())
                .with_context("effect", nova_canonical::Value::string("fs")),
            );
        }
    }

    if !diagnostics.is_empty() {
        return Err(ValidationFailure::new(Stage::Capability, diagnostics));
    }

    let declared: BTreeSet<String> = request
        .requires
        .effects
        .iter()
        .map(|effect| effect.as_str().to_owned())
        .collect();
    let mut required: BTreeSet<String> = BTreeSet::new();
    for (operation, _) in operations {
        for effect in operation.effects {
            required.insert(effect.as_str().to_owned());
        }
    }

    Ok(EffectSummary { declared, required })
}
