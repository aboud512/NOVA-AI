//! The rejection paths, across the whole stack.
//!
//! Every rejection carries a registered code; nothing is refused silently;
//! the session is ready again after a refused request; and the ordering —
//! admission before validation before execution — is observable.

use nova_agent_interface::NovaAgentInterface;
use nova_conformance::support::*;
use nova_types::Effect;

#[test]
fn an_unpublished_operation_is_refused_with_a_registered_code() {
    let interface = configured();
    let session = interface.open_session(grants_all()).expect("open");
    let text = nova_canonical::to_canonical_string(&graph_request("r-0001").payload)
        .replace("\"act.relu\"", "\"no.such.op\"");
    let payload = nova_canonical::parse(&text).expect("fixture parses");
    let request = nova_request::Request {
        payload,
        ..graph_request("r-0001")
    };
    let failure = interface
        .submit(&session, request)
        .expect_err("refused");
    assert_eq!(failure.codes(), vec!["NOVA1001"]);
    assert_eq!(
        interface.session_info(&session).expect("info").state.as_str(),
        "ready"
    );
}

#[test]
fn an_ungranted_effect_is_refused_with_the_precise_code() {
    let interface = configured();
    let session = interface
        .open_session(grants_with(&[Effect::Mem, Effect::Fs]))
        .expect("open");

    let mut request = graph_request("r-0001");
    request.requires.effects = vec![Effect::Mem, Effect::Net];
    let failure = interface.submit(&session, request).expect_err("refused");
    assert_eq!(failure.codes(), vec!["NOVA3005"]);

    let mut request = graph_request("r-0002");
    request.requires.effects = vec![Effect::Mem, Effect::Unsafe];
    let failure = interface.submit(&session, request).expect_err("refused");
    assert_eq!(failure.codes(), vec!["NOVA3004"]);

    let mut request = graph_request("r-0003");
    request.requires.effects = vec![Effect::Io];
    let failure = interface.submit(&session, request).expect_err("refused");
    assert_eq!(failure.codes(), vec!["NOVA3002"]);
}

#[test]
fn an_operation_the_session_cannot_pay_for_is_refused() {
    // configure_inference requires mem and fs; a session holding only mem
    // is refused at stage 4 even though the request declares mem only.
    let interface = configured();
    let session = interface
        .open_session(grants_with(&[Effect::Mem]))
        .expect("open");
    let request = nova_request::parse_str(
        r#"{
    "schema": "nova.request/1",
    "request_id": "r-0001",
    "client": { "name": "agent-host", "version": "0.1" },
    "intent": "configure_inference",
    "requires": { "effects": [ "mem" ] },
    "resources": { "mem_bytes": 268435456, "threads": 2, "wall_ms": 60000 },
    "seed": 7,
    "payload": {
        "architecture": {
            "family": "decoder_transformer",
            "params": { "vocab_size": 4096, "d_model": 256, "n_layers": 4, "n_heads": 4,
                        "n_kv_heads": 4, "d_ff": 688, "max_context": 1024,
                        "tie_embeddings": true },
            "norm": "rms", "activation": "swiglu", "position": "rope",
            "weights": { "id": "m://models/tiny", "version": "1.0.0",
                         "hash_alg": "sha256", "hash": "abc123" }
        },
        "inference": {
            "prompt": { "kind": "text", "value": "hello" },
            "sampling": { "strategy": "greedy", "max_tokens": 8 }
        }
    }
}"#,
    )
    .expect("fixture parses");
    let failure = interface.submit(&session, request).expect_err("refused");
    assert_eq!(failure.codes(), vec!["NOVA3002"]);
}

#[test]
fn a_checkpoint_path_without_declared_fs_is_refused() {
    let interface = configured();
    // The session must hold the checkpoint root, or admission refuses the
    // path itself with NOVA3006 before validation is reached.
    let grants = nova_agent_interface::CapabilityGrants {
        effects: vec![Effect::Mem, Effect::Fs],
        paths: vec!["ckpt/".to_owned()],
        intents: None,
        envelope: nova_session::ResourceEnvelope::new()
            .with_memory(1 << 30)
            .with_threads(4)
            .with_wall_clock(1_000_000),
    };
    let session = interface.open_session(grants).expect("open");
    let request = nova_request::parse_str(
        r#"{
    "schema": "nova.request/1",
    "request_id": "r-0001",
    "client": { "name": "agent-host", "version": "0.1" },
    "intent": "configure_training",
    "requires": { "effects": [ "mem" ] },
    "resources": { "mem_bytes": 1073741824, "threads": 2, "wall_ms": 600000 },
    "seed": 7,
    "payload": {
        "architecture": {
            "family": "decoder_transformer",
            "params": { "vocab_size": 4096, "d_model": 256, "n_layers": 4, "n_heads": 4,
                        "n_kv_heads": 4, "d_ff": 688, "max_context": 1024,
                        "tie_embeddings": true },
            "norm": "rms", "activation": "swiglu", "position": "rope",
            "weights": { "id": "m://models/tiny", "version": "1.0.0",
                         "hash_alg": "sha256", "hash": "abc123" }
        },
        "training": {
            "steps": 100,
            "optimizer": { "kind": "adamw", "lr": 3e-4 },
            "loss": { "kind": "cross_entropy" },
            "checkpoint": { "every_steps": 50, "keep_last": 1, "path": "ckpt/" }
        }
    }
}"#,
    )
    .expect("fixture parses");
    let failure = interface.submit(&session, request).expect_err("refused");
    assert_eq!(failure.codes(), vec!["NOVA3003"]);
}

#[test]
fn a_closed_session_refuses_submissions_with_a_registered_code() {
    let interface = configured();
    let session = interface.open_session(grants_all()).expect("open");
    interface.close_session(&session).expect("close");
    let failure = interface
        .submit(&session, graph_request("r-0001"))
        .expect_err("refused");
    assert_eq!(failure.codes(), vec!["NOVA7002"]);
}

#[test]
fn unknown_handles_are_refused_with_a_registered_code() {
    let interface = configured();
    let other = configured();
    let session = other.open_session(grants_all()).expect("open");
    let handle = other
        .submit(&session, graph_request("r-0002"))
        .expect("admitted");

    for failure in [
        interface.status(&handle).map(|_| ()),
        interface.result(&handle).map(|_| ()),
        interface.cancel(&handle).map(|_| ()),
        interface.events(&handle).map(|_| ()),
        interface.inspect_ir(&handle).map(|_| ()),
    ] {
        assert_eq!(
            failure.expect_err("unknown foreign handle").codes(),
            vec!["NOVA7005"]
        );
    }
}

#[test]
fn an_unpublished_benchmark_id_is_refused_with_a_registered_code() {
    let interface = configured();
    let session = interface.open_session(grants_all()).expect("open");
    let request = nova_request::parse_str(
        r#"{
    "schema": "nova.request/1",
    "request_id": "r-0001",
    "client": { "name": "agent-host", "version": "0.1" },
    "intent": "run_benchmark",
    "requires": { "effects": [ "mem", "fs" ] },
    "resources": { "mem_bytes": 268435456, "threads": 2, "wall_ms": 60000 },
    "payload": { "benchmark": { "id": "BM-NOPE-1" } }
}"#,
    )
    .expect("fixture parses");
    let failure = interface.submit(&session, request).expect_err("refused");
    assert_eq!(failure.codes(), vec!["NOVA1001"]);
}

#[test]
fn an_overflow_of_the_declared_memory_is_refused_with_a_registered_code() {
    let interface = configured();
    let session = interface
        .open_session(nova_agent_interface::CapabilityGrants::all(
            nova_session::ResourceEnvelope::new()
                .with_memory(1_048_576)
                .with_threads(1)
                .with_wall_clock(1_000),
        ))
        .expect("open");
    let mut request = graph_request("r-0001");
    // The request declares more than the session envelope holds.
    request.resources.mem_bytes = 268_435_456;
    let failure = interface.submit(&session, request).expect_err("refused");
    assert_eq!(failure.codes(), vec!["NOVA4001"]);
}
