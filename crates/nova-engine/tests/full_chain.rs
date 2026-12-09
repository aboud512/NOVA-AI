//! P6-A6 test suite — EOS stop + the full chain (Addendum to Phase 6,
//! 2026-11-14).
//!
//! Containers are built from the §4-shaped random fixture and the synthetic
//! tokenizer (seed 20260813) in-memory; nothing is committed. The weights
//! are random; the emitted bytes are never asserted to be meaningful.

use nova_engine::{
    RealModel, SamplingConfig, full_chain, generate_real,
};
use nova_models::Tokenizer;
use nova_models::fixture::{SPECIAL_EOS_ID, TINY_SEED, build_real_model, build_synthetic_tokenizer};
use nova_models::nvt::{TokenizerInventory, ReaderConfig as NvtReaderConfig};

const GREEDY: SamplingConfig = SamplingConfig {
    repetition_penalty: 1.0,
    temperature: 0.0,
    top_k: 0,
    top_p: 1.0,
    min_p: 0.0,
};

const REAL_SEED: u64 = 20260813;

fn load_model() -> RealModel {
    RealModel::from_bytes(&build_real_model(REAL_SEED)).expect("the §4-shaped fixture loads")
}

fn load_tokenizer() -> Tokenizer {
    let bytes = build_synthetic_tokenizer(TINY_SEED);
    let inventory = TokenizerInventory::from_bytes(&bytes, &NvtReaderConfig::default())
        .expect("the synthetic tokenizer inventory loads");
    Tokenizer::from_inventory(inventory).expect("the native byte-level BPE tokenizer builds")
}

#[test]
fn eos_id_comes_from_tokenizer_specials() {
    let tokenizer = load_tokenizer();
    let specials = tokenizer.specials();
    let eos: Vec<_> = specials.iter().filter(|s| s.name == "<eos>").collect();
    assert_eq!(eos.len(), 1, "exactly one `<eos>` special must exist");
    assert_eq!(eos[0].id, SPECIAL_EOS_ID, "the `<eos>` id comes from the special-token table");
    // The derivation in `full_chain` is exactly this lookup; the id 261 is
    // never hand-written there.
    let derived = specials.iter().find(|s| s.name == "<eos>").map(|s| s.id);
    assert_eq!(derived, Some(SPECIAL_EOS_ID));
    let unk = specials.iter().find(|s| s.name == "<unk>").map(|s| s.id);
    assert_eq!(unk, Some(SPECIAL_EOS_ID - 1));
}

#[test]
fn full_chain_input_bytes_roundtrip() {
    let model = load_model();
    let tokenizer = load_tokenizer();
    let bytes = b"01234567\x00\x01\xab".to_vec();
    let chain = full_chain(&model, &tokenizer, &bytes, &GREEDY, 20260813, 2)
        .expect("the full chain runs");
    assert_eq!(chain.input_bytes, bytes, "the chain must carry the input bytes verbatim");
    assert_eq!(chain.input_ids, tokenizer.encode(&bytes));
    // The input side of the chain is lossless: decode(encode(bytes)) == bytes.
    assert_eq!(
        tokenizer.decode(&chain.input_ids).expect("decode of the input ids succeeds"),
        bytes
    );
    assert_eq!(
        chain.report.tokens[..chain.input_ids.len()],
        chain.input_ids[..],
        "the prompt prefix of the generated sequence is the encoded input"
    );
    assert_eq!(
        chain.generated_ids,
        chain.report.tokens[chain.input_ids.len()..],
        "the generated ids are the suffix of the generated sequence"
    );
    assert_eq!(
        chain.output_bytes,
        tokenizer.decode(&chain.generated_ids).expect("decode of the generated ids succeeds")
    );
    assert_eq!(chain.report.tokens.len(), chain.input_ids.len() + chain.generated_ids.len());
}

#[test]
fn full_chain_is_deterministic_across_runs() {
    let model = load_model();
    let tokenizer = load_tokenizer();
    let bytes = b"deterministic seed, please".to_vec();
    let first = full_chain(&model, &tokenizer, &bytes, &GREEDY, 20260813, 3)
        .expect("chain run 1");
    let second = full_chain(&model, &tokenizer, &bytes, &GREEDY, 20260813, 3)
        .expect("chain run 2");
    assert_eq!(first.input_bytes, second.input_bytes);
    assert_eq!(first.input_ids, second.input_ids);
    assert_eq!(first.generated_ids, second.generated_ids);
    assert_eq!(first.output_bytes, second.output_bytes);
    assert_eq!(first.report.tokens, second.report.tokens);
    // The first call allocates private pages; the second restores from the
    // model-level registry and copy-on-writes the shared tail page, so the
    // page counts differ by design — the byte artefacts are the claim.
    assert_eq!(first.report.pages_shared, 0);
    assert!(second.report.pages_shared > 0);
}

#[test]
fn generation_stops_at_eos_when_sampled() {
    let model = load_model();
    let prompt = [7, 11, 3];
    // First, read the first token greedy decoding would emit.
    let probe = generate_real(&model, &prompt, &GREEDY, 42, 1, None).expect("the probe run");
    let first_token = probe.tokens[prompt.len()];
    // With that id as EOS, the same seed stops after exactly one token — the
    // emitted EOS token terminates generation.
    let stopped = generate_real(&model, &prompt, &GREEDY, 42, 5, Some(first_token))
        .expect("the EOS-stopped run");
    assert_eq!(stopped.tokens.len(), prompt.len() + 1, "generation must stop right after the sampled EOS");
    assert_eq!(stopped.tokens[prompt.len()], first_token);
    assert_eq!(stopped.decode_steps, 0, "the first token comes from prefill; there are no decode steps");
    // The EOS-stopped run matches the no-EOS run bitwise on the emitted prefix.
    let unstopped = generate_real(&model, &prompt, &GREEDY, 42, 5, None)
        .expect("the unstopped run");
    assert_eq!(
        stopped.tokens,
        unstopped.tokens[..stopped.tokens.len()].to_vec(),
        "the EOS-stopped sequence must equal the corresponding prefix of the unstopped one"
    );
}

#[test]
fn eos_in_prompt_does_not_terminate_immediately() {
    let model = load_model();
    // A prompt that leads with the EOS id: generation must not stop — the
    // stop applies only to sampled tokens.
    let report = generate_real(&model, &[SPECIAL_EOS_ID, 7, 11], &GREEDY, 1, 2, Some(SPECIAL_EOS_ID))
        .expect("the EOS-led prompt still generates");
    assert_eq!(
        report.tokens.len(),
        3 + 2,
        "a prompt-borne EOS must not terminate generation"
    );
    assert_eq!(report.decode_steps, 1);
}

#[test]
fn full_chain_empty_prompt_refused_with_nova2002() {
    let model = load_model();
    let tokenizer = load_tokenizer();
    let error = full_chain(&model, &tokenizer, b"", &GREEDY, 1, 1)
        .expect_err("an empty input must refuse");
    assert_eq!(error.code, "NOVA2002");
}

#[test]
fn no_eos_from_tokenizer_means_no_stop() {
    let model = load_model();
    // Explicit None: generation runs to max_new_tokens, no stop ever.
    let report = generate_real(&model, &[7, 11, 3], &GREEDY, 42, 3, None)
        .expect("the no-EOS generation runs");
    assert_eq!(report.tokens.len(), 3 + 3);
    assert_eq!(report.decode_steps, 2);
}
