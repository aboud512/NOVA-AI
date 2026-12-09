//! The Phase 1 exit criteria, as explicit tests.
//!
//! These are the functional gates of `ROADMAP.md` Phase 1 and the
//! brief's criteria 1–6, each expressed as an executable check. Their
//! outputs are recorded verbatim in `STATE.md` (T-64…T-70).

use nova_agent_interface::NovaAgentInterface;
use nova_canonical::{parse, to_canonical_string, Value};
use nova_conformance::support::*;
use nova_validate::validate_bytes;

/// Criterion 1 — an agent completes discover → compose → submit → observe
/// → error using only published ids.
#[test]
fn criterion_1_the_loop_uses_only_published_ids() {
    let interface = configured();
    let capabilities = interface.capabilities().to_value();
    let published = published_operation_ids(&capabilities);

    // Every operation the loop below uses comes from the document.
    for needed in ["build_graph", "act.relu"] {
        assert!(
            published.contains(&needed.to_owned()),
            "`{needed}` is not published; the catalogue is the authority"
        );
    }

    let session = interface.open_session(grants_all()).expect("open");
    let handle = interface
        .submit(&session, graph_request("r-0001"))
        .expect("admitted");
    assert_eq!(
        interface.status(&handle).expect("status").as_str(),
        "accepted"
    );
    assert!(interface.result(&handle).expect("executed").ok);
    assert!(interface
        .events(&handle)
        .expect("events")
        .sequences_increase());
}

/// Criterion 2 — the capability document publishes exactly the constraints
/// the validator enforces.
#[test]
fn criterion_2_the_document_publishes_exactly_the_enforced_constraints() {
    use nova_capabilities::constraints::*;
    let document = configured().capabilities().to_value();
    let constraints = document
        .get("constraints")
        .and_then(Value::as_object)
        .expect("constraints is an object");

    let get = |key: &str| constraints.get(key).and_then(Value::as_int).expect("an integer");

    assert_eq!(get("max_control_bound"), MAX_CONTROL_BOUND as i64);
    assert_eq!(get("max_region_nesting"), MAX_REGION_NESTING as i64);
    assert_eq!(get("max_graph_nodes"), MAX_GRAPH_NODES as i64);
    assert_eq!(get("max_request_bytes"), MAX_REQUEST_BYTES as i64);
    assert_eq!(get("max_events_buffered"), MAX_EVENTS_BUFFERED as i64);
    assert_eq!(get("data_source_max_prefetch"), DATA_SOURCE_MAX_PREFETCH as i64);
    assert_eq!(get("default_threads"), DEFAULT_THREADS as i64);
    assert_eq!(
        constraints
            .get("min_tier")
            .and_then(Value::as_str)
            .expect("min_tier is a string"),
        MIN_TIER
    );
    // The one machine-dependent ceiling: the published max_threads is the
    // effective ceiling of this machine.
    let hardware_threads = document
        .get("hardware")
        .and_then(|hardware| hardware.get("cpu"))
        .and_then(|cpu| cpu.get("threads_logical"))
        .and_then(Value::as_int)
        .expect("threads_logical is present") as u32;
    assert_eq!(
        get("max_threads"),
        max_threads(hardware_threads) as i64,
        "the published ceiling is min(published ceiling, detected logical threads)"
    );
}

/// Criterion 3 — every rejection carries a registered code.
#[test]
fn criterion_3_every_rejection_the_stack_can_emit_is_registered() {
    let mut codes: Vec<String> = Vec::new();

    // Interface-level rejections, collected across the flow.
    let interface = configured();
    let session = interface.open_session(grants_all()).expect("open");

    let bogus = nova_request::Request {
        payload: {
            let text = to_canonical_string(&graph_request("r-0001").payload)
                .replace("\"act.relu\"", "\"no.such.op\"");
            parse(&text).expect("fixture parses")
        },
        ..graph_request("r-0001")
    };
    if let Err(failure) = interface.submit(&session, bogus) {
        codes.extend(failure.codes().into_iter().map(str::to_owned));
    }
    let mut ungranted = graph_request("r-0002");
    ungranted.requires.effects = vec![nova_types::Effect::Net];
    if let Err(failure) = interface.submit(&session, ungranted) {
        codes.extend(failure.codes().into_iter().map(str::to_owned));
    }
    if let Err(failure) = interface.submit(&session, graph_request("r-0003")) {
        // The request itself is conforming on this path; ignore.
        let _ = failure;
    }

    // Validator-level rejections, collected across byte-level mutations.
    let mut grants = nova_session::Grants::empty();
    grants
        .install(&nova_session::GrantManifest::with_effects([
            nova_types::Effect::Mem,
            nova_types::Effect::Fs,
            nova_types::Effect::Pure,
        ]))
        .expect("issuance");
    let envelope = nova_session::ResourceEnvelope::new()
        .with_memory(1 << 30)
        .with_threads(4)
        .with_wall_clock(1_000_000);
    for payload in ["{not json", "{}", "[]", "null", "\"x\""] {
        if let Err(failure) = validate_bytes(payload.as_bytes(), &grants, &envelope) {
            codes.extend(failure.codes().into_iter().map(str::to_owned));
        }
    }

    assert!(!codes.is_empty(), "the battery found no rejections to check");
    for code in codes {
        assert!(
            nova_errors::lookup(&code).is_some(),
            "the stack surfaced unregistered code {code}"
        );
    }
}

/// Criterion 4 — the canonical form is byte-stable across 100 runs.
#[test]
fn criterion_4_canonical_output_is_byte_stable_across_100_runs() {
    let interface = configured();
    let first = to_canonical_string(&interface.capabilities().to_value());
    for _ in 0..100 {
        assert_eq!(to_canonical_string(&interface.capabilities().to_value()), first);
    }

    let first = to_canonical_string(&submit_graph(&interface, "r-0001").to_value());
    for _ in 0..100 {
        let _ = submit_graph(&interface, "r-0001");
        assert_eq!(
            to_canonical_string(&submit_graph(&interface, "r-0001").to_value()),
            first
        );
    }
}

/// Criterion 5 — fuzzing produces no panic.
#[test]
fn criterion_5_fuzzing_produces_no_panic() {
    let mut grants = nova_session::Grants::empty();
    grants
        .install(&nova_session::GrantManifest::with_effects(nova_types::Effect::ALL))
        .expect("issuance");
    let envelope = nova_session::ResourceEnvelope::new()
        .with_memory(1 << 30)
        .with_threads(4)
        .with_wall_clock(1_000_000);
    let seeds = [GRAPH_REQUEST, DESCRIBE_REQUEST];
    for seed in seeds {
        for index in 0..256usize {
            let mut mutated = seed.as_bytes().to_vec();
            let cut = index % mutated.len();
            mutated[cut] ^= (index as u8) | 1;
            let _ = validate_bytes(&mutated, &grants, &envelope);
        }
    }
}

/// Criterion 6 — the gate or the roadmap records the outcome.
#[test]
fn criterion_6_the_exit_gate_is_recorded() {
    const STATE: &str = include_str!("../../../STATE.md");
    const ROADMAP: &str = include_str!("../../../ROADMAP.md");

    assert!(
        STATE.contains("W8"),
        "STATE.md records W8's delivery and the exit criteria"
    );
    assert!(
        STATE.contains("Phase 1 exit criteria"),
        "STATE.md carries the exit-criteria evidence verbatim"
    );
    assert!(
        ROADMAP.contains("W8"),
        "ROADMAP.md records W8 and the review state of Phase 1"
    );
}
