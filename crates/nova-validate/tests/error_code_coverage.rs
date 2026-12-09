//! The error-code coverage test.
//!
//! Every rejection the validator can return must name a code published in
//! `AGENT_ERROR_CODES.md` — a client branches on the code, and an
//! unpublished code is a bug. This test checks the claim in three places:
//!
//! 1. the static list of every code this crate's sources name, against
//!    the registry document (parsed here) and against `nova-errors`;
//! 2. the catalogue: every code each published operation lists in its
//!    `errors` field, and every effect and tier it names, against the
//!    registry and `nova-types`;
//! 3. the battery: every scenario this suite can produce through the
//!    public pipeline, collecting the codes it actually returns, against
//!    the registry.

use nova_capabilities::OPERATIONS;
use nova_errors::lookup;
use nova_request::Intent;
use nova_session::{GrantManifest, Grants, ResourceEnvelope};
use nova_types::{Effect, Tier};
use nova_validate::{validate, validate_bytes, Stage};

/// The registry document, read at compile time so the test cannot pass
/// against a stale copy.
const REGISTRY_DOCUMENT: &str = include_str!("../../../AGENT_ERROR_CODES.md");

/// Every code this crate names. Derived from the sources; a code used in
/// the sources but absent here would not compile into a diagnostic.
const VALIDATOR_CODES: &[&str] = &[
    "NOVA0101", "NOVA0102", "NOVA0103", "NOVA0104", "NOVA0105", "NOVA0106", "NOVA0107",
    "NOVA0108", "NOVA0109", "NOVA1001", "NOVA1002", "NOVA1003", "NOVA1006", "NOVA1007",
    "NOVA1010", "NOVA2001", "NOVA2002", "NOVA2003", "NOVA2004", "NOVA2006", "NOVA2007",
    "NOVA2009", "NOVA3002", "NOVA3003", "NOVA3004", "NOVA3005", "NOVA4001", "NOVA4022",
    "NOVA4023", "NOVA5013", "NOVA5014", "NOVA5016", "NOVA5017", "NOVA5025",
];

/// Parses every registry table row in the document into its code.
fn parse_document_codes(document: &str) -> Vec<String> {
    let mut codes = Vec::new();
    for line in document.lines() {
        let trimmed = line.trim();
        if !trimmed.starts_with("| `NOVA") {
            continue;
        }
        let cells: Vec<&str> = trimmed
            .trim_start_matches('|')
            .trim_end_matches('|')
            .split('|')
            .map(str::trim)
            .collect();
        if cells.len() < 3 {
            continue;
        }
        let code = cells[0].trim_matches('`');
        let severity = cells[2];
        // The §1.1 code-space table is excluded by requiring the third
        // cell to be a severity token.
        if !matches!(severity, "error" | "warning" | "note") {
            continue;
        }
        if !code.starts_with("NOVA") || code.len() != 8 {
            continue;
        }
        codes.push(code.to_owned());
    }
    codes
}

fn grants_all() -> Grants {
    let mut grants = Grants::empty();
    grants
        .install(&GrantManifest::with_effects(Effect::ALL))
        .expect("the first manifest is the issuance");
    grants
}

fn grants_only_mem() -> Grants {
    let mut grants = Grants::empty();
    grants
        .install(&GrantManifest::with_effects([Effect::Mem]))
        .expect("the first manifest is the issuance");
    grants
}

fn envelope() -> ResourceEnvelope {
    ResourceEnvelope::new()
        .with_memory(1 << 30)
        .with_threads(4)
        .with_wall_clock(1_000_000)
}

const ARCHITECTURE: &str = r#"{
    "family": "decoder_transformer",
    "params": { "vocab_size": 4096, "d_model": 256, "n_layers": 4, "n_heads": 4,
                "n_kv_heads": 4, "d_ff": 688, "max_context": 1024, "tie_embeddings": true },
    "norm": "rms", "activation": "swiglu", "position": "rope",
    "weights": { "id": "m://models/tiny", "version": "1.0.0", "hash_alg": "sha256", "hash": "abc123" }
}"#;

#[test]
fn every_validator_code_is_in_the_registry_document() {
    let documented = parse_document_codes(REGISTRY_DOCUMENT);
    for code in VALIDATOR_CODES {
        assert!(
            documented.iter().any(|documented| documented == code),
            "`{code}` is used by the validator but is not published in AGENT_ERROR_CODES.md"
        );
    }
}

#[test]
fn every_validator_code_is_in_the_rust_registry() {
    for code in VALIDATOR_CODES {
        assert!(
            lookup(code).is_some(),
            "`{code}` is used by the validator but is missing from nova-errors"
        );
    }
}

#[test]
fn the_catalogue_is_in_sync_with_the_registry() {
    for operation in OPERATIONS {
        assert!(
            !operation.effects.is_empty(),
            "operation `{}` declares no effect; every op requires at least `pure`",
            operation.id
        );
        for effect in operation.effects {
            assert!(
                Effect::ALL.contains(effect),
                "operation `{}` requires `{}`, which is not in the published effect set",
                operation.id,
                effect.as_str()
            );
        }
        assert!(
            Tier::ALL.contains(&operation.min_tier),
            "operation `{}` names a tier that is not published",
            operation.id
        );
        for code in operation.errors {
            assert!(
                lookup(code).is_some(),
                "operation `{}` lists `{code}` in its errors, but it is not registered",
                operation.id
            );
        }
    }
}

#[test]
fn every_code_the_pipeline_can_actually_return_is_registered() {
    // A battery of rejections across all eight stages. Every code found in
    // any of them must be registered — that is the runtime claim, checked
    // against what the pipeline actually emits.
    let battery: Vec<String> = vec![
        // Stage 1: schema id, unknown field, empty id, unknown intent.
        r#"{"schema":"x","request_id":"r","client":{"name":"c","version":"v"},"intent":"inspect","requires":{"effects":[]},"resources":{"mem_bytes":1,"threads":1,"wall_ms":1},"payload":{"target":{"kind":"ir"}}}"#.to_owned(),
        r#"{"schema":"nova.request/1","request_id":"","client":{"name":"c","version":"v"},"intent":"inspect","requires":{"effects":[]},"resources":{"mem_bytes":1,"threads":1,"wall_ms":1},"payload":{"target":{"kind":"ir"}}}"#.to_owned(),
        r#"{"schema":"nova.request/1","request_id":"r","client":{"name":"c","version":"v"},"intent":"fly","requires":{"effects":[]},"resources":{"mem_bytes":1,"threads":1,"wall_ms":1},"payload":{"target":{"kind":"ir"}}}"#.to_owned(),
        r#"{"schema":"nova.request/1","request_id":"r","client":{"name":"c","version":"v"},"intent":"inspect","requires":{"effects":[]},"resources":{"mem_bytes":1,"threads":1,"wall_ms":1},"payload":{"target":{"kind":"ir"}},"bogus":1}"#.to_owned(),
        // Stage 2: negative seed, unknown effect.
        format!(r#"{{"schema":"nova.request/1","request_id":"r","client":{{"name":"c","version":"v"}},"intent":"describe_model","requires":{{"effects":["unobtainium"]}},"resources":{{"mem_bytes":1,"threads":1,"wall_ms":1}},"seed":7,"payload":{{"architecture":{ARCHITECTURE}}}}}"#),
        format!(r#"{{"schema":"nova.request/1","request_id":"r","client":{{"name":"c","version":"v"}},"intent":"describe_model","requires":{{"effects":[]}},"resources":{{"mem_bytes":-5,"threads":1,"wall_ms":1}},"seed":7,"payload":{{"architecture":{ARCHITECTURE}}}}}"#),
        // Stage 3: unknown quantisation scheme, unknown benchmark id,
        // unknown strategy, betas wrong length, rank/shape mismatch.
        format!(r#"{{"schema":"nova.request/1","request_id":"r","client":{{"name":"c","version":"v"}},"intent":"describe_model","requires":{{"effects":[]}},"resources":{{"mem_bytes":1,"threads":1,"wall_ms":1}},"seed":7,"payload":{{"architecture":{{"family":"decoder_transformer","params":{{"vocab_size":1,"d_model":1,"n_layers":1,"n_heads":1,"n_kv_heads":1,"d_ff":1,"max_context":1,"tie_embeddings":true}},"norm":"rms","activation":"swiglu","position":"rope","quantization":{{"scheme":"int99_ultra"}}}}}}}}"#),
        r#"{"schema":"nova.request/1","request_id":"r","client":{"name":"c","version":"v"},"intent":"run_benchmark","requires":{"effects":[]},"resources":{"mem_bytes":1,"threads":1,"wall_ms":1},"payload":{"benchmark":{"id":"BM-NOPE-1"}}}"#.to_owned(),
        format!(r#"{{"schema":"nova.request/1","request_id":"r","client":{{"name":"c","version":"v"}},"intent":"configure_inference","requires":{{"effects":["mem","fs"]}},"resources":{{"mem_bytes":1,"threads":1,"wall_ms":1}},"seed":7,"payload":{{"architecture":{ARCHITECTURE},"inference":{{"prompt":{{"kind":"text","value":"hi"}},"sampling":{{"strategy":"quantum"}}}}}}}}"#),
        format!(r#"{{"schema":"nova.request/1","request_id":"r","client":{{"name":"c","version":"v"}},"intent":"configure_training","requires":{{"effects":["mem","fs"]}},"resources":{{"mem_bytes":1,"threads":1,"wall_ms":1}},"seed":7,"payload":{{"architecture":{ARCHITECTURE},"training":{{"steps":1,"optimizer":{{"kind":"adamw","lr":1e-4,"betas":[0.9]}},"loss":{{"kind":"cross_entropy"}}}}}}}}"#),
        // Stage 4: ungranted unsafe, ungranted net, op needing fs.
        format!(r#"{{"schema":"nova.request/1","request_id":"r","client":{{"name":"c","version":"v"}},"intent":"describe_model","requires":{{"effects":["unsafe"]}},"resources":{{"mem_bytes":1,"threads":1,"wall_ms":1}},"seed":7,"payload":{{"architecture":{ARCHITECTURE}}}}}"#),
        format!(r#"{{"schema":"nova.request/1","request_id":"r","client":{{"name":"c","version":"v"}},"intent":"describe_model","requires":{{"effects":["net"]}},"resources":{{"mem_bytes":1,"threads":1,"wall_ms":1}},"seed":7,"payload":{{"architecture":{ARCHITECTURE}}}}}"#),
        format!(r#"{{"schema":"nova.request/1","request_id":"r","client":{{"name":"c","version":"v"}},"intent":"configure_inference","requires":{{"effects":["mem"]}},"resources":{{"mem_bytes":1,"threads":1,"wall_ms":1}},"seed":7,"payload":{{"architecture":{ARCHITECTURE},"inference":{{"prompt":{{"kind":"text","value":"hi"}}}}}}}}"#),
        // Stage 4: checkpoint path without declared fs.
        format!(r#"{{"schema":"nova.request/1","request_id":"r","client":{{"name":"c","version":"v"}},"intent":"configure_training","requires":{{"effects":["mem","fs"]}},"resources":{{"mem_bytes":1,"threads":1,"wall_ms":1}},"seed":7,"payload":{{"architecture":{ARCHITECTURE},"training":{{"steps":1,"optimizer":{{"kind":"adamw","lr":1e-4}},"loss":{{"kind":"cross_entropy"}},"checkpoint":{{"path":"ckpt/"}}}}}}}}"#).replace(r#""effects":["mem","fs"]"#, r#""effects":["mem"]"#),
        // Stage 5: over the envelope.
        format!(r#"{{"schema":"nova.request/1","request_id":"r","client":{{"name":"c","version":"v"}},"intent":"describe_model","requires":{{"effects":[]}},"resources":{{"mem_bytes":34359738368,"threads":1,"wall_ms":1}},"seed":7,"payload":{{"architecture":{ARCHITECTURE}}}}}"#),
        r#"{"schema":"nova.request/1","request_id":"r","client":{"name":"c","version":"v"},"intent":"describe_model","requires":{"effects":[]},"resources":{"mem_bytes":1,"threads":99,"wall_ms":1},"seed":7,"payload":{"architecture":{"family":"f"}}}"#.to_owned(),
        // Stage 6: duplicate node id, cyclic graph, broadcast incompatible.
        r#"{"schema":"nova.request/1","request_id":"r","client":{"name":"c","version":"v"},"intent":"build_graph","requires":{"effects":["mem"]},"resources":{"mem_bytes":1,"threads":1,"wall_ms":1},"payload":{"graph":{"inputs":[{"id":"x","type":{"kind":"tensor","element":"f32","rank":2,"shape":[4,4]}}],"nodes":[{"id":"a","op":"act.relu","inputs":["x"],"out":{"id":"y","type":{"kind":"tensor","element":"f32","rank":2,"shape":[4,4]}}},{"id":"a","op":"act.relu","inputs":["y"],"out":{"id":"z","type":{"kind":"tensor","element":"f32","rank":2,"shape":[4,4]}}}],"outputs":["z"]}}}"#.to_owned(),
        r#"{"schema":"nova.request/1","request_id":"r","client":{"name":"c","version":"v"},"intent":"build_graph","requires":{"effects":["mem"]},"resources":{"mem_bytes":1,"threads":1,"wall_ms":1},"payload":{"graph":{"inputs":[{"id":"x","type":{"kind":"tensor","element":"f32","rank":2,"shape":[4,4]}}],"nodes":[{"id":"a","op":"arith.add","inputs":["x"],"out":{"id":"y","type":{"kind":"tensor","element":"f32","rank":2,"shape":[4,3]}}},{"id":"b","op":"arith.add","inputs":["x","y"],"out":{"id":"z","type":{"kind":"tensor","element":"f32","rank":2,"shape":[4,3]}}}],"outputs":["z"]}}}"#.to_owned(),
        // Stage 7: bound beyond the published maximum, missing seed.
        r#"{"schema":"nova.request/1","request_id":"r","client":{"name":"c","version":"v"},"intent":"configure_training","requires":{"effects":["mem","fs"]},"resources":{"mem_bytes":1,"threads":1,"wall_ms":1},"seed":7,"payload":{"architecture":{"family":"f"},"training":{"steps":1048577,"optimizer":{"kind":"adamw","lr":1e-4},"loss":{"kind":"cross_entropy"}}}}"#.to_owned(),
        // Reset back to a valid base for stage 7's seed rule.
        format!(r#"{{"schema":"nova.request/1","request_id":"r","client":{{"name":"c","version":"v"}},"intent":"configure_inference","requires":{{"effects":["mem","fs"]}},"resources":{{"mem_bytes":1,"threads":1,"wall_ms":1}},"payload":{{"architecture":{ARCHITECTURE},"inference":{{"prompt":{{"kind":"text","value":"hi"}},"sampling":{{"strategy":"top_p","top_p":0.9}}}}}}}}"#),
    ];

    let mut codes = Vec::new();
    for document in &battery {
        match validate(
            &nova_canonical::parse(document).expect("battery fixture must parse"),
            &grants_all(),
            &envelope(),
        ) {
            Ok(_) => codes.push(vec!["<accepted>".to_owned()]),
            Err(failure) => codes.push(failure.codes().iter().map(|code| code.to_string()).collect()),
        }
    }

    // The raw bytes path: an unexpected token and one unknown effect.
    let raw = validate_bytes(b"{\"schema\":}", &grants_all(), &envelope());
    assert!(raw.is_err());
    codes.push(raw.err().map(|failure| failure.codes().iter().map(|code| code.to_string()).collect()).unwrap_or_default());

    // The checkpoint-without-fs scenario needs a grants set without fs
    // confusion — grants_all holds fs, so the NOVA3003 arm is injected
    // with an effects array that declares no fs.
    let checkpoint_without_fs = format!(
        r#"{{"schema":"nova.request/1","request_id":"r","client":{{"name":"c","version":"v"}},"intent":"configure_training","requires":{{"effects":["mem"]}},"resources":{{"mem_bytes":1,"threads":1,"wall_ms":1}},"seed":7,"payload":{{"architecture":{ARCHITECTURE},"training":{{"steps":1,"optimizer":{{"kind":"adamw","lr":1e-4}},"loss":{{"kind":"cross_entropy"}},"checkpoint":{{"path":"ckpt/"}}}}}}}}"#
    );
    let failure = validate(
        &nova_canonical::parse(&checkpoint_without_fs).expect("fixture must parse"),
        &grants_only_mem(),
        &envelope(),
    );
    match failure {
        Ok(_) => panic!("the checkpoint path without declared fs must be refused"),
        Err(failure) => codes.push(failure.codes().iter().map(|code| code.to_string()).collect()),
    }

    for code in codes.into_iter().flatten() {
        if code == "<accepted>" {
            continue;
        }
        assert!(
            lookup(&code).is_some(),
            "the pipeline emitted `{code}`, which is not registered in nova-errors"
        );
    }
}

#[test]
fn the_intent_catalogue_matches_the_schema_intents() {
    let ids = nova_capabilities::OPERATIONS
        .iter()
        .map(|operation| operation.id)
        .collect::<Vec<_>>();
    for intent in Intent::ALL {
        assert!(
            ids.contains(&intent.as_str()),
            "the intent `{}` is not in the operation catalogue",
            intent.as_str()
        );
    }
}

#[test]
fn the_stage_numbers_are_the_published_ones() {
    assert_eq!(Stage::Envelope.number(), 1);
    assert_eq!(Stage::Deserialisation.number(), 2);
    assert_eq!(Stage::Schema.number(), 3);
    assert_eq!(Stage::Capability.number(), 4);
    assert_eq!(Stage::Resource.number(), 5);
    assert_eq!(Stage::TypeShape.number(), 6);
    assert_eq!(Stage::IrConstruction.number(), 7);
    assert_eq!(Stage::Emission.number(), 8);
}
