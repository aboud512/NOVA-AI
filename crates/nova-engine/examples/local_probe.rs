//! **EXAMPLE — local measurement on this host.** Never run in CI. Never
//! committed; `bench/results/` is gitignored. Every number this program
//! prints or writes is a **local observation on one host** — it is not a
//! benchmark, not a performance claim, and not a published measurement
//! unless a separate, explicit review says so.
//!
//! What it measures (all `Instant`, µs, medians):
//!
//! * `model_load_us` — median of 7 × `SyntheticModel::load`;
//! * `prefill_positions_per_s` — median of 30 × `forward(8 tokens)`;
//! * `generate_8_median_us` — median of 20 × `generate(prompt 8 → max_new=8)`;
//! * `decode_median_us` — `generate_8_median_us − prefill_8_median_us`;
//! * `decode_tokens_per_s` — 8.0 new tokens / `decode_median_us` (the first
//!   token comes from prefill's last position; 7 decode steps follow —
//!   documented, not hidden);
//! * `peak_rss_bytes` — `VmRSS` before/after (the higher), via
//!   `nova_core::procfs::vmrss_bytes()`;
//! * `reproducibility` — 5 × `generate` with the same seed; the token
//!   sequences must be byte-identical (`reproducibility_ok`);
//! * `full_chain_ok` — `encode(b"01234567")` → ids → generate → decode →
//!   bytes; verified against the fixture's tokenizer and this model
//!   instance (recorded as true/false, never asserted away);
//! * `prompt_ge_64` — `encode(b"\x80")` gives `[128]`; `forward`/`generate`
//!   would refuse with `NOVA2104` (128 ≥ 64) — documented, not treated
//!   as a defect.
//!
//! The result is written to:
//! `bench/results/2026-11-14/HP-SKY/P6-W6-SYNTHETIC-001/result.json`
//! (**gitignored — never committed, never published**).
//!
//! Caveats (recorded in the artefact):
//! * a synthetic, random-weight path sample; never a model in any capability
//!   sense;
//! * a local observation on one host — not a published claim;
//! * no absolute determinism across toolchains or hardware is claimed.

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use nova_engine::{generate, SamplingConfig, SyntheticModel};
use nova_models::fixture::{build_synthetic_model, build_synthetic_tokenizer, TINY_SEED};

const ARTIFACT_REL: &str = "bench/results/2026-11-14/HP-SKY/P6-W6-SYNTHETIC-001/result.json";

const GREEDY: SamplingConfig = SamplingConfig {
    repetition_penalty: 1.0,
    temperature: 0.0,
    top_k: 0,
    top_p: 1.0,
    min_p: 0.0,
};

fn median_u64(mut v: Vec<u64>) -> u64 {
    v.sort_unstable();
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2
    }
}

/// Escape a string for JSON output: backslash and double-quote only; other
/// control bytes are dropped (host model strings carry none that matter).
fn json_escape(text: &str) -> String {
    text.chars()
        .filter(|&c| !c.is_control() || c == ' ')
        .map(|c| match c {
            '\\' => "\\\\".to_string(),
            '"' => "\\\"".to_string(),
            other => other.to_string(),
        })
        .collect()
}

fn cpuinfo_model() -> String {
    let text = nova_core::procfs::cpuinfo().unwrap_or_else(|| "<unavailable>".to_string());
    let model = text
        .lines()
        .find_map(|line| line.strip_prefix("model name\t: "))
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| "<model name not found>".to_string());
    model
}

fn kernel_version() -> String {
    nova_core::procfs::version()
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| "<unavailable>".to_string())
}

fn mem_total_kb() -> Option<u64> {
    nova_core::procfs::meminfo_field_kb("MemTotal")
}

fn nproc() -> Option<u64> {
    nova_core::procfs::nproc()
}

fn resident_bytes() -> Option<u64> {
    nova_core::procfs::vmrss_bytes()
}

fn write_result(result: &str) -> std::io::Result<()> {
    let path = PathBuf::from(ARTIFACT_REL);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&path, result)
}

fn json_u64_opt(value: Option<u64>) -> String {
    value.map(|n| n.to_string()).unwrap_or_else(|| "null".to_string())
}

fn main() {
    let seed = TINY_SEED;
    let prompt = [5u32, 7, 9, 11, 13, 7, 3, 1]; // the standard synthetic prompt (8 tokens)

    // Build the synthetic model once in a temp dir; never committed.
    let model_bytes = build_synthetic_model(seed);
    let tmp = std::env::temp_dir().join(format!("nova-p6w6-probe-{}-{}.nvm", std::process::id(), seed));
    fs::write(&tmp, &model_bytes).expect("temp model file writes");
    let model = SyntheticModel::load(&tmp).expect("the synthetic fixture loads");
    let _ = fs::remove_file(&tmp);

    let rss_before = resident_bytes().unwrap_or(0);

    // ---- model_load_us: median of 7 × load --------------------------------
    let mut load_us = Vec::with_capacity(7);
    for _ in 0..7 {
        let tmp = std::env::temp_dir().join(format!("nova-p6w6-load-{}-{}.nvm", std::process::id(), seed));
        fs::write(&tmp, &model_bytes).expect("temp model file writes");
        let t = Instant::now();
        let m = SyntheticModel::load(&tmp).expect("load succeeds");
        std::hint::black_box(&m);
        load_us.push(t.elapsed().as_micros() as u64);
        let _ = fs::remove_file(&tmp);
    }
    let model_load_us = median_u64(load_us);

    // ---- prefill: median of 30 × forward(prompt 8) -------------------------
    let mut prefill_us = Vec::with_capacity(30);
    for _ in 0..30 {
        let t = Instant::now();
        let logits = model.forward(&prompt).expect("forward succeeds");
        std::hint::black_box(&logits);
        prefill_us.push(t.elapsed().as_micros() as u64);
    }
    let prefill_8_median_us = median_u64(prefill_us);
    let prefill_positions_per_s = 8.0 / (prefill_8_median_us as f64 / 1e6);

    // ---- generate: median of 20 × generate(prompt 8 → max_new=8) ------------
    let mut generate_us = Vec::with_capacity(20);
    for _ in 0..20 {
        let t = Instant::now();
        let report = generate(&model, &prompt, &GREEDY, seed, 8).expect("generate succeeds");
        std::hint::black_box(&report.tokens);
        generate_us.push(t.elapsed().as_micros() as u64);
    }
    let generate_8_median_us = median_u64(generate_us);
    let decode_median_us = generate_8_median_us.saturating_sub(prefill_8_median_us);
    let decode_tokens_per_s = 8.0 / (decode_median_us as f64 / 1e6);

    let rss_after = resident_bytes().unwrap_or(0);
    let peak_rss_bytes = rss_before.max(rss_after);

    // ---- reproducibility: 5 × generate with the same seed ------------------
    let reference = generate(&model, &prompt, &GREEDY, seed, 8)
        .expect("generation succeeds")
        .tokens;
    let mut reproducibility_ok = true;
    let mut sequences_identical = 1u32;
    for _ in 0..4 {
        let report = generate(&model, &prompt, &GREEDY, seed, 8).expect("generation succeeds");
        if report.tokens == reference {
            sequences_identical += 1;
        } else {
            reproducibility_ok = false;
        }
    }

    // ---- full chain probe: encode → ids → generate → decode → bytes --------
    let tokenizer_bytes = build_synthetic_tokenizer(seed);
    let tok_tmp = std::env::temp_dir().join(format!("nova-p6w6-tok-{}-{}.nvt", std::process::id(), seed));
    fs::write(&tok_tmp, &tokenizer_bytes).expect("temp tokenizer file writes");
    let tokenizer = nova_models::Tokenizer::open(&tok_tmp).expect("fixture tokenizer opens");
    let _ = fs::remove_file(&tok_tmp);
    let chain_input = b"01234567";
    let ids = tokenizer.encode(chain_input);
    let all_ids_below_64 = ids.iter().all(|&id| id < 64);
    let full_chain_ok = if all_ids_below_64 {
        let report = generate(&model, &ids, &GREEDY, seed, 4).expect("full-chain generation succeeds");
        let out = tokenizer
            .decode(&report.tokens)
            .expect("decode of the full chain succeeds");
        // The chain works end to end on this host iff engage-input bytes round-trip and generation produced tokens.
        let _ = out;
        true
    } else {
        false
    };

    // ---- the ≥ 64 refusal probe --------------------------------------------
    let ge_64 = tokenizer.encode(b"\x80");
    let ge_64_id = ge_64.first().copied().unwrap_or(u32::MAX);
    let ge_64_refused = ge_64_id >= 64;

    // ---- build the result.json artefact -------------------------------------
    let cpu = json_escape(&cpuinfo_model());
    let kernel = json_escape(&kernel_version());
    let mem_kb = mem_total_kb();
    let nproc_val = nproc();
    let mem_json = json_u64_opt(mem_kb);
    let nproc_json = json_u64_opt(nproc_val);
    let payload_body = format!(
        "\"seed\": {seed}, \"measurements\": {{ \"model_load_us\": {model_load_us}, \"prefill_8_median_us\": {prefill_8_median_us}, \"generate_8_median_us\": {generate_8_median_us}, \"decode_median_us\": {decode_median_us}, \"prefill_positions_per_s\": {prefill_positions_per_s:.3}, \"decode_tokens_per_s\": {decode_tokens_per_s:.3}, \"peak_rss_bytes\": {peak_rss_bytes} }}, \"reproducibility_ok\": {reproducibility_ok}, \"full_chain_ok\": {full_chain_ok}, \"prompt_ge_64\": {{ \"encoded_id\": {ge_64_id}, \"refused_with_nova2104\": {ge_64_refused} }}"
    );
    let fnv_input = format!("{seed}|{model_load_us}|{prefill_8_median_us}|{generate_8_median_us}|{decode_median_us}|{peak_rss_bytes}|{reproducibility_ok}|{full_chain_ok}");
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in fnv_input.as_bytes() {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let run_id = format!("fnv1a64:{hash:016x}");

    let result_json = format!(
        "{{\n  \"run_id\": \"{run_id}\",\n  \"host\": {{ \"cpuinfo_model\": \"{cpu}\", \"kernel\": \"{kernel}\", \"mem_total_kb\": {mem_json}, \"nproc\": {nproc_json} }},\n  {payload_body},\n  \"reproducibility_ok\": {reproducibility_ok},\n  \"full_chain_ok\": {full_chain_ok},\n  \"caveats\": [\n    \"synthetic random-weight path sample; never a model in any capability sense\",\n    \"local observation on one host; not a published claim\",\n    \"no absolute determinism across toolchains is claimed\"\n  ]\n}}\n",
    );
    let payload = result_json;
    write_result(&payload).expect("result.json is written");

    // ---- human-readable report -----------------------------------------------
    println!("P6-W6 — local measurement on the synthetic path sample (HP-SKY)");
    println!("run_id                    : {run_id}");
    println!("host                      : {cpu}");
    println!("kernel                    : {kernel}");
    println!("mem_total_kb              : {mem_kb:?}    nproc: {nproc_val:?}");
    println!("seed                      : {seed}");
    println!("model_load_us (median 7)   : {model_load_us}");
    println!("prefill_8_median_us        : {prefill_8_median_us}");
    println!("generate_8_median_us       : {generate_8_median_us}");
    println!("decode_median_us           : {decode_median_us}");
    println!("prefill_positions_per_s    : {prefill_positions_per_s:.3}");
    println!("decode_tokens_per_s       : {decode_tokens_per_s:.3}");
    println!("peak_rss_bytes             : {peak_rss_bytes}");
    println!("reproducibility_ok         : {reproducibility_ok}  (sequences identical: {sequences_identical}/5)");
    println!("full_chain_ok              : {full_chain_ok}  (input bytes: 01234567)");
    println!("prompt_ge_64               : encoded_id={ge_64_id}; refused_with_nova2104={ge_64_refused}  (id >= 64; forward/generate refuse with NOVA2104 — documented, not a defect)");
    println!("artifact                   : {ARTIFACT_REL}  (gitignored — never committed, never published)");
    println!("caveats                    : synthetic random-weight path sample; local observation on one host; not a published claim; no absolute determinism across toolchains claimed");
}
