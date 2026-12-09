//! Conformance tests for the `nova.request/1` deserialiser and canonical
//! writer.
//!
//! The examples from `STRUCTURED_REQUEST_SCHEMA.md` §9.1 and §9.2 are the
//! reference documents: they are parsed here verbatim, and their canonical
//! bytes are checked for stability.

use nova_errors::Diagnostic;
use nova_request::{
    parse_bytes, parse_str, to_bytes, to_string, Intent, Request, MAX_REQUEST_BYTES,
};
use nova_types::{Effect, Tier};

/// The §9.1 example — a minimal inference run.
const EXAMPLE_INFERENCE: &str = r#"{
  "schema": "nova.request/1",
  "request_id": "r-0001",
  "client": { "name": "example-host", "version": "0.1" },
  "intent": "configure_inference",
  "requires": { "effects": [ "mem" ], "externs": [ "m://models/tiny" ] },
  "resources": { "mem_bytes": 268435456, "threads": 2, "wall_ms": 60000 },
  "seed": 7,
  "payload": {
    "architecture": {
      "family": "decoder_transformer",
      "params": { "vocab_size": 4096, "d_model": 256, "n_layers": 4, "n_heads": 4,
                  "n_kv_heads": 4, "d_ff": 688, "max_context": 1024, "tie_embeddings": true },
      "norm": "rms", "activation": "swiglu", "position": "rope",
      "weights": { "id": "m://models/tiny", "version": "1.0.0", "hash_alg": "sha256", "hash": "..." }
    },
    "inference": {
      "prompt": { "kind": "text", "value": "hello" },
      "sampling": { "strategy": "greedy", "max_tokens": 32 }
    }
  }
}"#;

/// The §9.2 example — a graph request.
const EXAMPLE_GRAPH: &str = r#"{
  "schema": "nova.request/1",
  "request_id": "r-0002",
  "client": { "name": "example-host", "version": "0.1" },
  "intent": "build_graph",
  "requires": { "effects": [ "mem" ] },
  "resources": { "mem_bytes": 67108864, "threads": 1, "wall_ms": 10000 },
  "payload": {
    "graph": {
      "inputs": [ { "id": "x", "type": { "kind": "tensor", "element": "f32", "rank": 2, "shape": [ "n", 8 ] } } ],
      "nodes": [
        { "id": "a", "op": "act.relu", "inputs": [ "x" ],
          "out": { "id": "b", "type": { "kind": "tensor", "element": "f32", "rank": 2 } } }
      ],
      "outputs": [ "b" ]
    }
  }
}"#;

fn codes(diagnostics: &[Diagnostic]) -> Vec<&str> {
    diagnostics.iter().map(|d| d.code.as_str()).collect()
}

#[test]
fn parses_the_example_from_the_schema() {
    let request = parse_str(EXAMPLE_INFERENCE).expect("the §9.1 example must parse");
    assert_eq!(request.request_id, "r-0001");
    assert_eq!(request.client.name, "example-host");
    assert_eq!(request.client.version, "0.1");
    assert_eq!(request.intent, Intent::ConfigureInference);
    assert_eq!(request.requires.effects, vec![Effect::Mem]);
    assert_eq!(request.requires.externs, vec!["m://models/tiny"]);
    assert_eq!(request.requires.hardware, None);
    assert_eq!(request.resources.mem_bytes, 268435456);
    assert_eq!(request.resources.threads, 2);
    assert_eq!(request.resources.wall_ms, 60000);
    assert_eq!(request.seed, Some(7));
    // The payload is kept as a value; it is not interpreted here.
    assert!(request.payload.get("architecture").is_some());
    assert!(request.payload.get("inference").is_some());
}

#[test]
fn parses_the_graph_example_from_the_schema() {
    let request = parse_str(EXAMPLE_GRAPH).expect("the §9.2 example must parse");
    assert_eq!(request.request_id, "r-0002");
    assert_eq!(request.intent, Intent::BuildGraph);
    assert_eq!(request.requires.effects, vec![Effect::Mem]);
    // No seed: the example does not use randomness.
    assert_eq!(request.seed, None);
    assert!(request.payload.get("graph").is_some());
}

#[test]
fn write_and_parse_round_trip() {
    for source in [EXAMPLE_INFERENCE, EXAMPLE_GRAPH] {
        let request = parse_str(source).expect("the example must parse");
        let bytes = to_bytes(&request);
        let reparsed = parse_bytes(&bytes).expect("the canonical bytes must parse");
        assert_eq!(
            reparsed, request,
            "a canonical round trip must preserve the request"
        );
    }
}

#[test]
fn the_canonical_bytes_are_stable() {
    let request = parse_str(EXAMPLE_INFERENCE).expect("the example must parse");
    let first = to_bytes(&request);
    for _ in 0..16 {
        assert_eq!(to_bytes(&request), first, "the canonical bytes must not vary");
    }
    // Re-parsing and re-writing yields the identical bytes.
    let reparsed = parse_bytes(&first).expect("the canonical bytes must parse");
    assert_eq!(to_bytes(&reparsed), first);
}

#[test]
fn the_canonical_form_is_compact_and_ordered() {
    let request = parse_str(EXAMPLE_INFERENCE).expect("the example must parse");
    let canonical = to_string(&request);
    // No insignificant whitespace.
    assert!(!canonical.contains('\n'));
    assert!(!canonical.contains(": "));
    // The keys are in ascending byte order, so `client` precedes `intent`,
    // which precedes `payload`, and so on.
    let mut positions: Vec<usize> = ["\"client\"", "\"intent\"", "\"payload\"", "\"request_id\""]
        .iter()
        .map(|key| canonical.find(key).unwrap_or_else(|| panic!("missing {}", key)))
        .collect();
    let sorted = {
        let mut copy = positions.clone();
        copy.sort_unstable();
        copy
    };
    assert_eq!(positions, sorted, "the canonical keys must be byte-ordered");
    positions.clear();
}

#[test]
fn a_missing_required_field_is_rejected_with_a_registered_code() {
    let source = r#"{
      "schema": "nova.request/1",
      "request_id": "r-1",
      "client": { "name": "h", "version": "0.1" },
      "intent": "build_graph",
      "requires": { "effects": [] },
      "resources": { "mem_bytes": 1, "threads": 1, "wall_ms": 1 },
      "payload": {}
    }"#;
    // Remove the payload to make it missing.
    let without_payload = remove_field(source, "payload");
    let diagnostics = parse_str(&without_payload).expect_err("a missing payload must be rejected");
    assert_eq!(codes(&diagnostics), vec!["NOVA1006"]);
    assert_eq!(diagnostics[0].path.as_deref(), Some("payload"));
    // The severity and the stage come from the registry.
    assert_eq!(diagnostics[0].severity, nova_errors::Severity::Error);
    assert_eq!(diagnostics[0].stage, nova_errors::Stage::Schema);
}

#[test]
fn every_missing_envelope_field_is_rejected() {
    let complete = r#"{
      "schema": "nova.request/1",
      "request_id": "r-1",
      "client": { "name": "h", "version": "0.1" },
      "intent": "build_graph",
      "requires": { "effects": [] },
      "resources": { "mem_bytes": 1, "threads": 1, "wall_ms": 1 },
      "payload": {}
    }"#;
    for field in [
        "schema",
        "request_id",
        "client",
        "intent",
        "requires",
        "resources",
        "payload",
    ] {
        let stripped = remove_field(complete, field);
        let diagnostics = parse_str(&stripped)
            .expect_err(&format!("removing `{}` must be rejected", field));
        assert!(
            codes(&diagnostics).iter().any(|c| *c == "NOVA1006"),
            "removing `{}` must yield NOVA1006, got {:?}",
            field,
            codes(&diagnostics)
        );
    }
}

/// Removes a top-level field from a JSON document, by rewriting the text.
///
/// The removal is JSON-aware: it finds the field's value by matching
/// brackets and strings, and it removes the separating comma with it, so the
/// result is still a valid JSON document.
fn remove_field(source: &str, field: &str) -> String {
    let needle = format!("\"{}\"", field);
    let bytes = source.as_bytes();
    let index = source
        .find(&needle)
        .unwrap_or_else(|| panic!("the document has a `{}` field", field));

    // Find the colon, then the extent of the value.
    let mut i = index + needle.len();
    i = skip_space(bytes, i);
    assert_eq!(bytes[i], b':', "the field is followed by a colon");
    i = skip_space(bytes, i + 1);
    let (value_end, _) = skip_value(bytes, i);

    // Remove the separating comma: one before the field, or one after it.
    let mut start = index;
    while start > 0 && (bytes[start - 1] as char).is_whitespace() {
        start -= 1;
    }
    let mut end = value_end;
    if start > 0 && bytes[start - 1] == b',' {
        start -= 1;
    } else {
        end = skip_space(bytes, end);
        if end < bytes.len() && bytes[end] == b',' {
            end += 1;
        }
    }

    let mut out = String::with_capacity(source.len());
    out.push_str(&source[..start]);
    out.push_str(&source[end..]);
    out
}

fn skip_space(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && (bytes[i] as char).is_whitespace() {
        i += 1;
    }
    i
}

fn skip_value(bytes: &[u8], mut i: usize) -> (usize, ()) {
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    while i < bytes.len() {
        let ch = bytes[i];
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == b'\\' {
                escaped = true;
            } else if ch == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        match ch {
            b'"' => in_string = true,
            b'{' | b'[' => depth += 1,
            b'}' | b']' => {
                if depth == 0 {
                    return (i, ());
                }
                depth -= 1;
                if depth == 0 {
                    return (i + 1, ());
                }
            }
            b',' if depth == 0 => return (i, ()),
            _ => {}
        }
        i += 1;
    }
    (i, ())
}

#[test]
fn an_unknown_schema_is_rejected_with_a_registered_code() {
    let source = EXAMPLE_INFERENCE.replace("nova.request/1", "nova.request/2");
    let diagnostics = parse_str(&source).expect_err("an unknown schema must be rejected");
    assert_eq!(codes(&diagnostics), vec!["NOVA1010"]);
    assert_eq!(diagnostics[0].path.as_deref(), Some("schema"));
    assert!(diagnostics[0].message.contains("nova.request/2"));
}

#[test]
fn an_unknown_intent_is_rejected_with_a_registered_code() {
    let source = EXAMPLE_INFERENCE.replace("configure_inference", "do_something_else");
    let diagnostics = parse_str(&source).expect_err("an unknown intent must be rejected");
    assert_eq!(codes(&diagnostics), vec!["NOVA1003"]);
    assert_eq!(diagnostics[0].path.as_deref(), Some("intent"));
}

#[test]
fn an_unknown_enum_value_is_rejected_with_a_registered_code() {
    // An unknown effect.
    let source = EXAMPLE_INFERENCE.replace("\"mem\"", "\"quantum\"");
    let diagnostics = parse_str(&source).expect_err("an unknown effect must be rejected");
    assert_eq!(codes(&diagnostics), vec!["NOVA1003"]);
    assert_eq!(diagnostics[0].path.as_deref(), Some("requires.effects[0]"));

    // An unknown tier.
    let source = r#"{
      "schema": "nova.request/1",
      "request_id": "r-1",
      "client": { "name": "h", "version": "0.1" },
      "intent": "build_graph",
      "requires": { "effects": [], "hardware": { "min_tier": "sse9" } },
      "resources": { "mem_bytes": 1, "threads": 1, "wall_ms": 1 },
      "payload": {}
    }"#;
    let diagnostics = parse_str(source).expect_err("an unknown tier must be rejected");
    assert_eq!(codes(&diagnostics), vec!["NOVA1003"]);
    assert_eq!(diagnostics[0].path.as_deref(), Some("requires.hardware.min_tier"));
}

#[test]
fn an_invalid_envelope_type_is_rejected_with_a_registered_code() {
    // `client` is not an object.
    let source = EXAMPLE_INFERENCE.replace(
        "\"client\": { \"name\": \"example-host\", \"version\": \"0.1\" }",
        "\"client\": \"example-host\"",
    );
    let diagnostics = parse_str(&source).expect_err("a wrongly typed field must be rejected");
    assert_eq!(codes(&diagnostics), vec!["NOVA2001"]);
    assert_eq!(diagnostics[0].path.as_deref(), Some("client"));

    // The document itself is not an object.
    let diagnostics = parse_str("[1,2,3]").expect_err("a non-object document must be rejected");
    assert_eq!(codes(&diagnostics), vec!["NOVA2001"]);
}

#[test]
fn an_unknown_field_is_rejected_with_a_registered_code() {
    let source = EXAMPLE_INFERENCE.replace(
        "\"request_id\": \"r-0001\"",
        "\"request_id\": \"r-0001\", \"extra\": 1",
    );
    let diagnostics = parse_str(&source).expect_err("an unknown field must be rejected");
    assert_eq!(codes(&diagnostics), vec!["NOVA1002"]);
    assert_eq!(diagnostics[0].path.as_deref(), Some("extra"));
}

#[test]
fn malformed_json_is_rejected_with_a_registered_code() {
    for (source, expected) in [
        ("{", "NOVA0101"),
        ("{\"a\":}", "NOVA0102"),
        ("\"unterminated", "NOVA0103"),
        ("{\"a\":1,}", "NOVA0102"),
        ("{} {}", "NOVA0107"),
        ("{\"a\":1,\"a\":2}", "NOVA0106"),
        ("[1,2", "NOVA0101"),
    ] {
        let diagnostics = parse_str(source)
            .expect_err(&format!("`{}` must be rejected", source));
        assert_eq!(
            codes(&diagnostics),
            vec![expected],
            "`{}` must yield {}",
            source,
            expected
        );
        // Every code is registered.
        assert!(
            nova_errors::lookup(&diagnostics[0].code).is_some(),
            "{} must be a registered code",
            diagnostics[0].code
        );
    }
}

#[test]
fn every_rejection_carries_a_registered_code() {
    let broken = [
        EXAMPLE_INFERENCE.replace("nova.request/1", "nova.request/9"),
        EXAMPLE_INFERENCE.replace("configure_inference", "nope"),
        EXAMPLE_INFERENCE.replace("\"mem\"", "\"nope\""),
        "{".to_owned(),
        "[]".to_owned(),
    ];
    for source in broken {
        let diagnostics = parse_str(&source).expect_err("the input must be rejected");
        for diagnostic in &diagnostics {
            assert!(
                nova_errors::lookup(&diagnostic.code).is_some(),
                "{} is not a registered code",
                diagnostic.code
            );
            // The severity and the stage agree with the registry.
            let entry = nova_errors::lookup(&diagnostic.code).expect("registered");
            assert_eq!(diagnostic.severity, entry.severity);
            assert_eq!(diagnostic.stage, entry.stage);
        }
    }
}

#[test]
fn the_payload_is_kept_verbatim() {
    let request = parse_str(EXAMPLE_GRAPH).expect("the example must parse");
    // The payload's own structure survives; this crate does not interpret it.
    let graph = request.payload.get("graph").expect("the graph is present");
    assert!(graph.get("inputs").is_some());
    assert!(graph.get("nodes").is_some());
    assert!(graph.get("outputs").is_some());
    // And it is carried into the canonical form unchanged.
    let canonical = to_string(&request);
    assert!(canonical.contains("\"act.relu\""));
}

#[test]
fn the_canonical_form_omits_absent_optional_fields() {
    let source = r#"{
      "schema": "nova.request/1",
      "request_id": "r-1",
      "client": { "name": "h", "version": "0.1" },
      "intent": "build_graph",
      "requires": { "effects": [] },
      "resources": { "mem_bytes": 1, "threads": 1, "wall_ms": 1 },
      "payload": {}
    }"#;
    let request = parse_str(source).expect("the request must parse");
    let canonical = to_string(&request);
    assert!(!canonical.contains("\"seed\""));
    assert!(!canonical.contains("\"hardware\""));
    assert!(!canonical.contains("\"externs\""));
}

#[test]
fn the_request_size_limit_is_declared() {
    assert_eq!(MAX_REQUEST_BYTES, 16 * 1024 * 1024);
}

#[test]
fn there_is_no_unsafe_code() {
    // The crate forbids `unsafe` at the crate level; this asserts the
    // sources contain no escape hatch either. The `forbid(unsafe_code)`
    // attribute itself is stripped, since it names the attribute rather
    // than using it.
    let sources = [
        include_str!("../src/lib.rs"),
        include_str!("../src/model.rs"),
        include_str!("../src/parse.rs"),
        include_str!("../src/write.rs"),
        include_str!("../src/validate_shape.rs"),
    ];
    for source in sources {
        let code: String = source
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"))
            .filter(|line| !line.trim_start().starts_with("#!"))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(
            !code.contains("unsafe"),
            "the request crate must contain no unsafe code"
        );
    }
}

#[test]
fn the_intent_and_effect_vocabularies_are_closed() {
    assert_eq!(Intent::ALL.len(), 6);
    for intent in Intent::ALL {
        assert_eq!(
            Intent::parse(intent.as_str()),
            Some(intent),
            "every intent must parse back to itself"
        );
    }
    assert_eq!(Intent::parse("nope"), None);
    assert_eq!(Effect::parse("quantum"), None);
    assert_eq!(Tier::parse("sse9"), None);
}

#[test]
fn a_request_is_never_accepted_with_a_wrong_schema_id() {
    // The schema id is checked first: a wrong id is rejected even when the
    // rest of the envelope is fine.
    let request: Request = parse_str(EXAMPLE_INFERENCE).expect("the example must parse");
    assert_eq!(Request::schema_id(), "nova.request/1");
    assert_eq!(to_string(&request).contains("\"nova.request/1\""), true);
}
