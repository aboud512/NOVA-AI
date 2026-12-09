//! The capability matrix test.
//!
//! For every combination of (a) the effects a request declares, and
//! (b) the effects the session grants, the documented rule decides the
//! outcome — and the validator must agree with it:
//!
//! > An intent is accepted iff every effect it declares, **and** every
//! > effect the catalogue operations it uses require, is granted. A
//! > refusal names the first missing effect in the published effect
//! > order (`pure, mem, io, fs, net, unsafe`) for the declared set, then
//! > in the catalogue order for the operations' set. The code names the
//! > effect's family: `NOVA3004` for `unsafe`, `NOVA3005` for `net`, and
//! > `NOVA3002` otherwise.
//!
//! The matrix covers the five grantable effects in all 2^5 = 32 subsets
//! for the declared set and all 2^5 = 32 subsets for the granted set, for
//! three intents:
//!
//! * `describe_model` — its operation requires `pure` only;
//! * `build_graph` with one `act.relu` node — its operations require
//!   `mem`;
//! * `configure_inference` — its operation requires `mem` and `fs`.
//!
//! 3 × 32 × 32 = 3072 cases.

use nova_canonical::parse;
use nova_session::{GrantManifest, Grants, ResourceEnvelope};
use nova_types::Effect;
use nova_validate::validate;

const ARCHITECTURE: &str = r#"{
    "family": "decoder_transformer",
    "params": { "vocab_size": 4096, "d_model": 256, "n_layers": 4, "n_heads": 4,
                "n_kv_heads": 4, "d_ff": 688, "max_context": 1024, "tie_embeddings": true },
    "norm": "rms", "activation": "swiglu", "position": "rope",
    "weights": { "id": "m://models/tiny", "version": "1.0.0", "hash_alg": "sha256", "hash": "abc123" }
}"#;

const GRANTABLE: [Effect; 5] = [
    Effect::Mem,
    Effect::Io,
    Effect::Fs,
    Effect::Net,
    Effect::Unsafe,
];

/// All subsets of the grantable effects, in a fixed order.
fn subsets() -> Vec<Vec<Effect>> {
    let mut subsets = Vec::new();
    for mask in 0..(1u32 << GRANTABLE.len()) {
        let mut subset = Vec::new();
        for (index, effect) in GRANTABLE.iter().enumerate() {
            if mask & (1 << index) != 0 {
                subset.push(*effect);
            }
        }
        subsets.push(subset);
    }
    subsets
}

fn grant_with(effects: &[Effect]) -> Grants {
    let mut grants = Grants::empty();
    grants
        .install(&GrantManifest::with_effects(effects.iter().copied()))
        .expect("the first manifest is the issuance");
    grants
}

fn envelope() -> ResourceEnvelope {
    ResourceEnvelope::new()
        .with_memory(1 << 30)
        .with_threads(4)
        .with_wall_clock(1_000_000)
}

fn document(intent: &str, effects_json: &str) -> String {
    let payload = match intent {
        "describe_model" => format!(r#"{{ "architecture": {ARCHITECTURE} }}"#),
        "build_graph" => r#"{ "graph": {
            "inputs": [ { "id": "x", "type": { "kind": "tensor", "element": "f32",
                "rank": 2, "shape": [4, 4] } } ],
            "nodes": [ { "id": "a", "op": "act.relu", "inputs": ["x"],
                "out": { "id": "y", "type": { "kind": "tensor", "element": "f32", "rank": 2, "shape": [4, 4] } } } ],
            "outputs": ["y"] } }"#
            .to_owned(),
        "configure_inference" => format!(
            r#"{{ "architecture": {ARCHITECTURE},
                 "inference": {{ "prompt": {{ "kind": "text", "value": "hi" }},
                    "sampling": {{ "strategy": "greedy", "max_tokens": 8 }} }} }}"#
        ),
        _ => unreachable!("the matrix covers exactly these intents"),
    };
    format!(
        r#"{{
    "schema": "nova.request/1",
    "request_id": "r-matrix",
    "client": {{ "name": "agent-host", "version": "0.1" }},
    "intent": "{intent}",
    "requires": {{ "effects": [ {effects_json} ] }},
    "resources": {{ "mem_bytes": 67108864, "threads": 2, "wall_ms": 60000 }},
    "seed": 7,
    "payload": {payload}
}}"#
    )
}

/// The effects the catalogue operations of each intent require, in
/// catalogue order.
fn operation_effects(intent: &str) -> &'static [Effect] {
    match intent {
        "describe_model" => &[Effect::Pure],
        "build_graph" => &[Effect::Mem],
        "configure_inference" => &[Effect::Mem, Effect::Fs],
        _ => unreachable!("the matrix covers exactly these intents"),
    }
}

/// The code a refusal names for a missing effect.
fn code_for(effect: Effect) -> &'static str {
    match effect {
        Effect::Unsafe => "NOVA3004",
        Effect::Net => "NOVA3005",
        _ => "NOVA3002",
    }
}

/// The first missing effect in the published effect order.
///
/// `pure` needs no grant and is therefore always present.
fn first_missing(required: &[Effect], granted: &[Effect]) -> Option<Effect> {
    Effect::ALL
        .iter()
        .copied()
        .filter(|effect| *effect != Effect::Pure)
        .find(|effect| required.contains(effect) && !granted.contains(effect))
}

/// The documented expected outcome for (intent, declared, granted).
fn expected(
    intent: &str,
    declared: &[Effect],
    granted: &[Effect],
) -> Result<(), &'static str> {
    if let Some(missing) = first_missing(declared, granted) {
        return Err(code_for(missing));
    }
    if let Some(missing) = first_missing(operation_effects(intent), granted) {
        return Err(code_for(missing));
    }
    Ok(())
}

#[test]
fn the_capability_matrix_holds_for_every_declared_and_granted_set() {
    let subsets = subsets();
    let envelope = envelope();
    let mut mismatches = Vec::new();

    for intent in ["describe_model", "build_graph", "configure_inference"] {
        for declared in &subsets {
            let effects_json = declared
                .iter()
                .map(|effect| format!("\"{}\"", effect.as_str()))
                .collect::<Vec<_>>()
                .join(", ");
            let text = document(intent, &effects_json);
            let document = parse(&text).expect("the fixture must parse");

            for granted in &subsets {
                let grants = grant_with(granted);
                let actual = validate(&document, &grants, &envelope);
                match (expected(intent, declared, granted), actual) {
                    (Ok(()), Ok(_)) => {}
                    (Err(expected_code), Err(failure)) => {
                        if failure.codes().first().copied() != Some(expected_code) {
                            mismatches.push(format!(
                                "{intent} declared=[{}] granted=[{}]: expected first code {expected_code}, got {:?}",
                                names(declared),
                                names(granted),
                                failure.codes()
                            ));
                        }
                    }
                    (Ok(()), Err(failure)) => mismatches.push(format!(
                        "{intent} declared=[{}] granted=[{}]: expected acceptance, got {:?}",
                        names(declared),
                        names(granted),
                        failure.codes()
                    )),
                    (Err(expected_code), Ok(_)) => mismatches.push(format!(
                        "{intent} declared=[{}] granted=[{}]: expected {expected_code}, got acceptance",
                        names(declared),
                        names(granted)
                    )),
                }
            }
        }
    }

    assert!(
        mismatches.is_empty(),
        "the capability matrix disagrees in {} cases:\n{}",
        mismatches.len(),
        mismatches.join("\n")
    );
}

fn names(effects: &[Effect]) -> String {
    effects
        .iter()
        .map(|effect| effect.as_str())
        .collect::<Vec<_>>()
        .join(", ")
}
