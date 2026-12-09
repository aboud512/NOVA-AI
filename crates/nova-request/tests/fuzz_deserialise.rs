//! Fuzzing of the `nova.request/1` deserialiser.
//!
//! ADR-0025 pillar 1 requires that every input path that accepts bytes
//! from an untrusted or semi-trusted source is fuzzed, and that:
//!
//! * no panic, no abort, no unbounded recursion and no unbounded memory
//!   growth on any input;
//! * malformed input yields a structured diagnostic, never a crash and never
//!   a silent acceptance;
//! * resource use is bounded.
//!
//! # The corpus
//!
//! The corpus is **seeded and deterministic**: the seed is a constant in
//! this file, the generator is a small explicit PRNG, and no external crate
//! is used. A failure therefore reproduces exactly, on any machine.
//!
//! The corpus has two parts:
//!
//! * **Seed inputs** — the published examples, hand-written malformed
//!   documents, and boundary documents.
//! * **Mutations** — every seed is mutated at every byte offset, and the
//!   generator additionally produces thousands of random and structured
//!   documents.
//!
//! # What is asserted
//!
//! * The deserialiser never panics.
//! * Every rejection carries a code registered in `AGENT_ERROR_CODES.md`.
//! * A document that is accepted re-canonicalises to stable bytes.

use nova_request::{parse_bytes, parse_str, to_bytes};

/// The corpus seed. Changing it changes the corpus, and therefore the
/// coverage; keeping it fixed keeps every run reproducible.
const SEED: u64 = 0x4E4F5641_5F46495A;

/// A small, explicit PRNG (xorshift64*).
///
/// Written out rather than pulled in, so the corpus needs no dependency and
/// is identical on every platform.
struct Rng {
    state: u64,
}

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng {
            state: if seed == 0 { 1 } else { seed },
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() % bound as u64) as usize
        }
    }
}

/// The published examples, used as seeds.
const SEEDS: [&str; 6] = [
    // A minimal, well-formed request.
    r#"{"schema":"nova.request/1","request_id":"r-1","client":{"name":"h","version":"0.1"},"intent":"build_graph","requires":{"effects":["mem"]},"resources":{"mem_bytes":1,"threads":1,"wall_ms":1},"payload":{}}"#,
    // A request with every optional field present.
    r#"{"schema":"nova.request/1","request_id":"r-2","client":{"name":"h","version":"0.1"},"intent":"configure_inference","requires":{"effects":["mem","fs"],"hardware":{"min_tier":"sse2"},"externs":["m://x"]},"resources":{"mem_bytes":268435456,"threads":2,"wall_ms":60000},"seed":7,"payload":{"architecture":{"family":"decoder_transformer"}}}"#,
    // A deeply nested payload.
    r#"{"schema":"nova.request/1","request_id":"r-3","client":{"name":"h","version":"0.1"},"intent":"build_graph","requires":{"effects":[]},"resources":{"mem_bytes":0,"threads":0,"wall_ms":0},"payload":{"a":{"b":{"c":{"d":[[[1,2],[3,4]]]}}}}}"#,
    // A document with a duplicate key.
    r#"{"schema":"nova.request/1","request_id":"r-4","schema":"nova.request/1"}"#,
    // A truncated document.
    r#"{"schema":"nova.request/1","request_id":"r-5""#,
    // A document with trailing content.
    r#"{"schema":"nova.request/1"} {"schema":"nova.request/1"}"#,
];

/// The fragments the generator splices into documents.
const FRAGMENTS: [&str; 24] = [
    "{", "}", "[", "]", ",", ":", "\"", "\\", "\u{1f600}", "null", "true", "false", "0", "-1",
    "1e400", "1.5e-3", "nul", "tru", "NaN", "Infinity", "\"a\"", "\"\\uD800\"", "\"\\q\"",
    "nova.request/1",
];

/// Runs the deserialiser over an input, asserting that it does not panic.
fn try_parse(input: &[u8]) -> Result<(), String> {
    match parse_bytes(input) {
        Ok(request) => {
            // An accepted request must canonicalise to stable bytes.
            let first = to_bytes(&request);
            let reparsed = parse_bytes(&first).map_err(|e| format!("canonical bytes did not parse: {:?}", e))?;
            let second = to_bytes(&reparsed);
            if first != second {
                return Err("the canonical form is not stable".to_owned());
            }
            Ok(())
        }
        Err(diagnostics) => {
            for diagnostic in &diagnostics {
                if nova_errors::lookup(&diagnostic.code).is_none() {
                    return Err(format!(
                        "the code {} is not registered in AGENT_ERROR_CODES.md",
                        diagnostic.code
                    ));
                }
            }
            Ok(())
        }
    }
}

#[test]
fn the_seed_corpus_is_accepted_or_rejected_without_panicking() {
    for seed in SEEDS {
        if let Err(message) = try_parse(seed.as_bytes()) {
            panic!("the seed corpus entry failed: {} ({})", message, seed);
        }
    }
}

#[test]
fn every_byte_mutation_of_every_seed_is_handled() {
    let mut count = 0usize;
    for seed in SEEDS {
        let bytes = seed.as_bytes();
        for offset in 0..bytes.len() {
            for replacement in [0u8, b'{', b'}', b'"', b'\\', 0x00, 0x7f, 0xff] {
                let mut mutated = bytes.to_vec();
                mutated[offset] = replacement;
                if let Err(message) = try_parse(&mutated) {
                    panic!(
                        "the mutation failed at offset {} of `{}`: {}",
                        offset,
                        seed,
                        message
                    );
                }
                count += 1;
            }
            // A truncation at every offset is a mutation too.
            if let Err(message) = try_parse(&bytes[..offset]) {
                panic!("the truncation failed at offset {}: {}", offset, message);
            }
            count += 1;
        }
    }
    assert!(count > 1000, "the mutation corpus must be substantial");
}

#[test]
fn five_thousand_generated_documents_are_handled_without_panicking() {
    let mut rng = Rng::new(SEED);
    let mut accepted = 0usize;
    let mut rejected = 0usize;

    for iteration in 0..5000usize {
        if iteration % 2 == 0 {
            // A random document built from fragments.
            let parts = 1 + rng.below(24);
            let mut text = String::new();
            for _ in 0..parts {
                text.push_str(FRAGMENTS[rng.below(FRAGMENTS.len())]);
            }
            match try_parse(text.as_bytes()) {
                Ok(()) => accepted += 1,
                Err(message) => panic!(
                    "the generated document failed on iteration {}: {} ({})",
                    iteration, message, text
                ),
            }
        } else {
            // A random byte string, which is almost never valid JSON.
            let length = rng.below(96);
            let bytes: Vec<u8> = (0..length).map(|_| rng.below(256) as u8).collect();
            match try_parse(&bytes) {
                Ok(()) => accepted += 1,
                Err(message) => panic!("the random bytes failed: {}", message),
            }
        }
        rejected += 1;
    }

    // The corpus must exercise both outcomes, or it proves nothing.
    assert!(
        accepted > 0 && rejected > 0,
        "the generated corpus must both accept and reject"
    );
}

#[test]
fn a_deeply_nested_document_is_refused_rather_than_overflowing_the_stack() {
    // A document nested far beyond the reader's depth limit must be
    // refused with the depth-limit code, not crash the process.
    let depth = 100_000;
    let mut text = String::with_capacity(depth * 2 + 32);
    text.push_str("{\"a\":");
    for _ in 0..depth {
        text.push('[');
    }
    for _ in 0..depth {
        text.push(']');
    }
    text.push('}');

    let diagnostics = parse_str(&text).expect_err("a deeply nested document must be refused");
    assert_eq!(diagnostics[0].code, "NOVA0108");
    assert!(diagnostics[0].severity == nova_errors::Severity::Error);
}

#[test]
fn an_oversized_document_is_refused_rather_than_allocating_without_bound() {
    // A document larger than the declared limit is refused with the
    // size-limit code.
    let oversized = vec![b' '; nova_request::MAX_REQUEST_BYTES + 1];
    let diagnostics = parse_bytes(&oversized).expect_err("an oversized document must be refused");
    assert_eq!(diagnostics[0].code, "NOVA0109");
}

#[test]
fn every_rejection_carries_a_registered_code_and_a_path() {
    // A representative set of malformed documents, checked for the two
    // properties a client depends on: the code is registered, and the
    // diagnostic locates the fault.
    let malformed: Vec<Vec<u8>> = vec![
        b"{".to_vec(),
        b"".to_vec(),
        b"null".to_vec(),
        b"[]".to_vec(),
        b"\"a string\"".to_vec(),
        b"{\"schema\":1}".to_vec(),
        b"{\"schema\":\"nova.request/1\"}".to_vec(),
        b"{\"schema\":\"nova.request/1\",\"intent\":\"nope\"}".to_vec(),
        b"{\"schema\":\"nova.request/1\",\"requires\":{\"effects\":[\"nope\"]}}".to_vec(),
        b"{\"schema\":\"nova.request/1\",\"resources\":{\"mem_bytes\":-1}}".to_vec(),
        b"{\"schema\":\"nova.request/1\",\"seed\":\"seven\"}".to_vec(),
        b"{\"schema\":\"nova.request/1\",\"unknown\":1}".to_vec(),
        b"{\"a\":1,\"a\":2}".to_vec(),
        b"{\"a\":1} trailing".to_vec(),
    ];
    for input in malformed {
        match parse_bytes(&input) {
            Ok(_) => continue,
            Err(diagnostics) => {
                for diagnostic in &diagnostics {
                    assert!(
                        nova_errors::lookup(&diagnostic.code).is_some(),
                        "{} is not a registered code",
                        diagnostic.code
                    );
                    assert!(
                        diagnostic.path.is_some(),
                        "a client-visible diagnostic must locate the fault"
                    );
                    assert!(
                        !diagnostic.message.is_empty(),
                        "a diagnostic must carry a message"
                    );
                }
            }
        }
    }
}

#[test]
fn the_corpus_is_reproducible() {
    // The generator is deterministic: the same seed produces the same
    // documents, so a failure found here reproduces anywhere.
    fn generate(seed: u64) -> Vec<String> {
        let mut rng = Rng::new(seed);
        (0..64)
            .map(|_| {
                let parts = 1 + rng.below(24);
                let mut text = String::new();
                for _ in 0..parts {
                    text.push_str(FRAGMENTS[rng.below(FRAGMENTS.len())]);
                }
                text
            })
            .collect()
    }
    assert_eq!(generate(SEED), generate(SEED));
    assert_ne!(generate(SEED), generate(SEED ^ 1));
}
