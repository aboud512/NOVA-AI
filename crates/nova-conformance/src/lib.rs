//! The Phase 1 conformance suite (W8).
//!
//! One target per concern — `agent_flow`, `reject_path`,
//! `canonical_determinism`, `fuzz_corpus`, `ipc_parity`, `exit_gates` —
//! each green on its own. No external process is spawned, nothing is
//! written to the filesystem, and no clock or random source beyond the
//! seeded PRNG inside `fuzz_corpus` appears anywhere.
//!
//! The suites exist to answer one question at the end of Phase 1:
//! *can an agent, using only the published catalogue and documents, run
//! the full loop and be refused where it should be refused, every
//! rejection carrying a published code, deterministically?* The answer is
//! assembled here from the same crates the interface ships, not from a
//! separate harness.

#![forbid(unsafe_code)]

/// The shared flow the suites use.
pub mod support {
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;

    use nova_agent_interface::{
        CapabilityGrants, LocalNovaAgentInterface, NovaAgentInterface,
    };
    use nova_canonical::Value;
    use nova_request::{parse_str, Request};
    use nova_session::ResourceEnvelope;
    use nova_types::Effect;

    /// A graph request whose only node op is `act.relu`.
    pub const GRAPH_REQUEST: &str = r#"{
    "schema": "nova.request/1",
    "request_id": "r-0001",
    "client": { "name": "agent-host", "version": "0.1" },
    "intent": "build_graph",
    "requires": { "effects": [ "mem" ] },
    "resources": { "mem_bytes": 67108864, "threads": 1, "wall_ms": 10000 },
    "payload": {
        "graph": {
            "inputs": [
                { "id": "x", "type": { "kind": "tensor", "element": "f32", "rank": 2,
                    "shape": [4, 4] } }
            ],
            "nodes": [
                { "id": "a", "op": "act.relu", "inputs": ["x"],
                  "out": { "id": "y", "type": { "kind": "tensor", "element": "f32",
                    "rank": 2, "shape": [4, 4] } } }
            ],
            "outputs": ["y"]
        }
    }
}"#;

    /// A conforming `describe_model` request.
    pub const DESCRIBE_REQUEST: &str = r#"{
    "schema": "nova.request/1",
    "request_id": "r-0002",
    "client": { "name": "agent-host", "version": "0.1" },
    "intent": "describe_model",
    "requires": { "effects": [ "pure" ] },
    "resources": { "mem_bytes": 1048576, "threads": 1, "wall_ms": 1000 },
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
        }
    }
}"#;

    /// Grants everything with a comfortable envelope.
    pub fn grants_all() -> CapabilityGrants {
        CapabilityGrants::all(
            ResourceEnvelope::new()
                .with_memory(1 << 30)
                .with_threads(4)
                .with_wall_clock(1_000_000),
        )
    }

    /// Grants exactly the effects, with the same comfortable envelope.
    pub fn grants_with(effects: &[Effect]) -> CapabilityGrants {
        CapabilityGrants::with_effects(
            effects.iter().copied(),
            ResourceEnvelope::new()
                .with_memory(1 << 30)
                .with_threads(4)
                .with_wall_clock(1_000_000),
        )
    }

    /// A graph request parsed to the typed model.
    pub fn graph_request(request_id: &str) -> Request {
        let text = GRAPH_REQUEST.replace("\"r-0001\"", &format!("\"{request_id}\""));
        parse_str(&text).expect("the fixture must parse")
    }

    /// An interface with the production stub executor installed.
    pub fn configured() -> LocalNovaAgentInterface {
        let interface = LocalNovaAgentInterface::new();
        interface.set_executor(nova_stub_executor::StubExecutor::new());
        interface
    }

    /// Two freshly configured interfaces used by parity and determinism tests.
    pub fn two_configured() -> (LocalNovaAgentInterface, LocalNovaAgentInterface) {
        (configured(), configured())
    }

    /// The call counter a conformance flow can share, if an executor
    /// invocation count is needed.
    pub fn call_counter() -> Arc<AtomicUsize> {
        Arc::new(AtomicUsize::new(0))
    }

    /// The result document of a submitted graph request on a fresh session.
    pub fn submit_graph(
        interface: &LocalNovaAgentInterface,
        request_id: &str,
    ) -> nova_agent_interface::ResultDocument {
        let session = interface.open_session(grants_all()).expect("open");
        let handle = interface
            .submit(&session, graph_request(request_id))
            .expect("the request is admitted");
        interface.result(&handle).expect("the executor runs")
    }

    /// Splits a canonical document's operations list into their ids.
    pub fn published_operation_ids(document: &Value) -> Vec<String> {
        document
            .get("operations")
            .map(Value::as_array)
            .expect("operations is an array")
            .iter()
            .map(|entry| {
                entry
                    .get("id")
                    .and_then(Value::as_str)
                    .expect("the id is a string")
                    .to_owned()
            })
            .collect()
    }
}
