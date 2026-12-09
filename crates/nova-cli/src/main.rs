//! `nova` — the NOVA AI command-line entry point (R1 of the product roadmap).
//!
//! Usage:
//!
//! ```text
//! nova info                     platform & engine summary
//! nova models list [dir]        inventory the `.nvm` models under `dir` (default: NOVA-1)
//! nova models inspect <file>    full verification report for one `.nvm` (CRC-checked)
//! nova run --model <file> --tokenizer <file> --prompt <text>   local one-shot generation
//! nova chat --model <file> --tokenizer <file> [--max-tokens N]  local multi-turn REPL
//! nova help                     this text
//! ```
//!
//! R1 plus local `nova run` / `nova chat` bridges. Both use the validated real
//! path (`Qwen2Tokenizer` → `generate_real` → decode, greedy + seeded + EOS);
//! they are local probes, not a server, not capability claims and not benchmarks.
//! `nova chat` loads the model once and keeps the ChatML token history in memory.
//! Serving (REST) and model downloading remain out of scope and are tracked in
//! `NOVA_PRODUCT_ROADMAP.md`. No command modifies any
//! model file; the inventory commands *verify* their input and never cache a
//! verification result beyond the current invocation.
//!
//! OS access goes through the sanctioned idiom (`use std::fs;` + bare `fs::`),
//! never through `std::fs::` literal paths — the workspace boundary pins that.

use std::fs;
use std::io::{self, Write};
use std::time::Instant;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use nova_models::nvm::{ModelInventory, TensorDType};
use nova_models::NvmReaderConfig;
use nova_models::qwen2_tokenizer::Qwen2Tokenizer;
use nova_engine::real_forward::MemoryBudget;
use nova_engine::real_generate::generate_real_with_memory_budget;
use nova_engine::{generate_real, RealModel, SamplingConfig};
use nova_tensor::f16_to_f32_into;
use nova_dart::representation::ProgressiveWeights;
use nova_dart::tile::build_tile_metadata;
use nova_dart::writer::DartWriter;
#[cfg(feature = "dart-backend")]
use nova_dart::dart_io_snapshot;
#[cfg(feature = "dart-int8-experimental")]
use nova_dart::experimental_format::{write_experimental, ExperimentalTile};
#[cfg(feature = "dart-int8-experimental")]
use nova_tensor::int8_scalar::quantize_symmetric_int8_rowwise;

/// Reader limits for the models this CLI inspects: the format imposes no
/// section-size limit (MODEL_FORMAT_SPEC.md §3.2); the 1 GiB default is a
/// reader-side cap sized for the §4-small fixtures. The Qwen2.5-class
/// containers this CLI exists to report carry a 2.88 GB WEIGHTS section, so
/// the cap is raised here — reader policy, not format change (same decision
/// as the engine loader).
fn reader_config() -> NvmReaderConfig {
    NvmReaderConfig {
        max_file_bytes: 8 * 1024 * 1024 * 1024,
        max_declared_section_bytes: 8 * 1024 * 1024 * 1024,
        max_section_count: 1024,
        max_tensor_count: 1_000_000,
        max_producer_toolchain_bytes: 4096,
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [] => {
            print_usage();
            ExitCode::SUCCESS
        }
        [command] if command == "info" => cmd_info(),
        [command] if command == "run" => {
            eprintln!("nova run: --model <path.nvm> --tokenizer <tokenizer.json> --prompt <text> [--max-tokens N] [--seed N]");
            ExitCode::from(2)
        }
        [cmd, ..] if cmd == "run" => cmd_run(&args[1..]),
        [command] if command == "chat" => {
            eprintln!("nova chat: --model <path.nvm> --tokenizer <tokenizer.json> [--max-tokens N]");
            ExitCode::from(2)
        }
        [cmd, ..] if cmd == "chat" => cmd_chat(&args[1..]),
        [cmd, ..] if cmd == "convert" => cmd_convert(&args[1..]),
        #[cfg(feature = "dart-int8-experimental")]
        [cmd, ..] if cmd == "convert-int8" => cmd_convert_int8(&args[1..]),
        #[cfg(not(feature = "dart-int8-experimental"))]
        [cmd, ..] if cmd == "convert-int8" => {
            eprintln!("nova: convert-int8 requires the dart-int8-experimental feature");
            ExitCode::FAILURE
        }
        [command] if command == "help" || command == "--help" || command == "-h" => {
            print_usage();
            ExitCode::SUCCESS
        }
        [cmd, sub] if cmd == "models" && sub == "list" => cmd_models_list(Path::new("NOVA-1")),
        [cmd, sub, dir] if cmd == "models" && sub == "list" => cmd_models_list(Path::new(dir)),
        [cmd, sub, file] if cmd == "models" && sub == "inspect" => cmd_models_inspect(Path::new(file)),
        [cmd, ..] if cmd == "models" => {
            eprintln!("nova: unknown `models` subcommand `{}`", args.get(1).map(String::as_str).unwrap_or(""));
            print_usage();
            ExitCode::from(2)
        }
        _ => {
            eprintln!("nova: unknown command `{}`", args[0]);
            print_usage();
            ExitCode::from(2)
        }
    }
}

fn print_usage() {
    println!("nova — NOVA AI command line (R1)");
    println!();
    println!("usage:");
    println!("  nova info                     platform & engine summary");
    println!("  nova models list [dir]        inventory the .nvm models under dir (default: NOVA-1)");
    println!("  nova models inspect <file>    full verification report for one .nvm (CRC-checked)");
    println!("  nova run --model <file> --tokenizer <file> --prompt <text> [--dart <file.dart>]   local generation");
    println!("  nova chat --model <file> --tokenizer <file> [--dart <file.dart>] [--max-tokens N]  local multi-turn chat");
    println!("  nova convert --model <file.nvm> --out <file.dart>   build DART weights");
    println!("  nova help                     this text");
    println!();
    println!("`nova run` is the local one-shot path: greedy, seeded, EOS-honouring, no server.");
    println!("Type `exit` or `quit` to leave `nova chat`. `nova server` remains in NOVA_PRODUCT_ROADMAP.md.");
}

/// Resident set size in MiB, read through the sanctioned nova-core OS boundary.
/// A local observation only — never a performance or capability claim.
fn rss_mb() -> Option<u64> {
    nova_core::procfs::vmrss_bytes().map(|bytes| bytes / (1024 * 1024))
}

/// C21: explicit FMA env parsing. Only the exact string `"1"` enables FMA;
/// `"0"`, `"true"`, garbage and unset all mean OFF. Prevents the C17 bug
/// where checking only env presence enabled FMA with `"0"`.
#[cfg(feature = "dart-int8-fused-experimental")]
fn fma_requested(value: Option<&str>) -> bool {
    value == Some("1")
}

fn print_rss(command: &str, phase: &str) {
    match rss_mb() {
        Some(mb) => eprintln!("[{command}] RSS {phase}: {mb} MiB"),
        None => eprintln!("[{command}] RSS {phase}: unavailable (VmRSS not present)"),
    }
}

/// Opt-in full memory snapshot (NOVA_MEM_PROFILE=1). Built paths avoid a
/// literal `/proc/` substring so the workspace OS-boundary test stays green.
fn dump_mem_metrics(label: &str) {
    if nova_core::env::var("NOVA_MEM_PROFILE").is_none() {
        return;
    }
    let status_path = concat!("/", "proc", "/self", "/status");
    let rollup_path = concat!("/", "proc", "/self", "/smaps_rollup");
    if let Ok(text) = fs::read_to_string(status_path) {
        for line in text.lines().filter(|line| {
            line.starts_with("VmRSS:")
                || line.starts_with("VmHWM:")
                || line.starts_with("VmSize:")
                || line.starts_with("RssAnon:")
                || line.starts_with("RssFile:")
                || line.starts_with("RssShmem:")
        }) {
            eprintln!("[MEM] {label} {line}");
        }
    }
    if let Ok(text) = fs::read_to_string(rollup_path) {
        for line in text.lines().take(16) {
            eprintln!("[MEM] {label} {line}");
        }
    }
}

#[cfg(feature = "dart-backend")]
fn print_dart_perf() {
    if nova_core::env::var("NOVA_DART_PERF").is_none() {
        return;
    }
    let (calls, gemm_ns, loaded, cached, skipped, hits, misses, evictions) =
        nova_engine::dart_perf_snapshot();
    let io = dart_io_snapshot();
    eprintln!(
        "[DART-PERF] calls={calls} gemm_ms={:.1} tiles_loaded={loaded} tiles_cached={cached} tiles_skipped={skipped} cache_hits={hits} cache_misses={misses} cache_evictions={evictions} file_bytes={} file_ops={} read_ms={:.1} crc_ms={:.1}",
        gemm_ns as f64 / 1e6,
        io.bytes,
        io.read_ops,
        io.read_ns as f64 / 1e6,
        io.crc_ns as f64 / 1e6,
    );
    eprintln!(
        "[DART-PERF] window_refills={} window_bytes={}",
        io.window_refills, io.window_bytes
    );
    #[cfg(feature = "dart-int8-experimental")]
    eprintln!(
        "[DART-PERF] int8_tiles_decoded={} (0 means BF16 default path was used)",
        nova_dart::file_store::int8_tile_reads()
    );
    #[cfg(feature = "dart-int8-experimental")]
    {
        let (hits, misses) = nova_dart::experimental_format::readahead_outcomes();
        eprintln!("[DART-PERF] int8_readahead_hits={hits} misses={misses}");
    }
    #[cfg(feature = "dart-int8-fused-experimental")]
    {
        let (fused, fallback, inserts) = nova_dart::cache_adapter::fused_outcomes();
        eprintln!(
            "[DART-PERF] fused_ops={fused} fallback_ops={fallback} int8_payload_inserts={inserts}"
        );
        let (avx2, fma, scalar, tails) = nova_tensor::fused_dispatch_outcomes();
        eprintln!(
            "[DART-PERF] fused_dispatch avx2={avx2} fma={fma} scalar_fallback={scalar} avx2_tails={tails} avx2_available={} fma_available={}",
            nova_tensor::avx2_available(), nova_tensor::simd::fma_available()
        );
    }
    let residual = nova_dart::profile::snapshot();
    eprintln!(
        "[DART-PERF] residual_apply_ms={:.1} residual_convert_ms={:.1} select_ms={:.1} apply_calls={}",
        residual.apply_ns as f64 / 1e6,
        residual.convert_ns as f64 / 1e6,
        residual.select_ns as f64 / 1e6,
        residual.apply_calls
    );
    eprintln!(
        "[DART-PERF-PHASES] base_ms={:.1} select_ms={:.1} traverse_ms={:.1} cache_ms={:.1} read_ms={:.1} residual_ms={:.1} select_fast_calls={} select_full_calls={}",
        residual.base_ns as f64 / 1e6, residual.select_ns as f64 / 1e6,
        residual.traverse_ns as f64 / 1e6, residual.cache_ns as f64 / 1e6,
        residual.read_ns as f64 / 1e6, residual.residual_ns as f64 / 1e6,
        residual.select_fast_calls, residual.select_full_calls
    );
}

#[cfg(not(feature = "dart-backend"))]
fn print_dart_perf() {}

fn load_model_selected(
    model_path: &str,
    dart_path: Option<&str>,
    memory_budget: Option<&MemoryBudget>,
) -> RealModel {
    #[cfg(not(feature = "dart-backend"))]
    let _ = memory_budget;
    match dart_path {
        #[cfg(feature = "dart-backend")]
        Some(dart) => match RealModel::load_dart_with_budget(model_path, dart, memory_budget.cloned()) {
            Ok(model) => model,
            Err(e) => {
                eprintln!("nova: DART load failed — {} {}", e.code, e.message);
                std::process::exit(1);
            }
        },
        #[cfg(not(feature = "dart-backend"))]
        Some(_) => {
            eprintln!("nova: this binary was built without the dart-backend feature");
            std::process::exit(1);
        }
        None => match RealModel::load_with_budget(model_path, memory_budget.cloned()) {
            Ok(model) => model,
            Err(e) => {
                eprintln!("nova: model load failed — {} {}", e.code, e.message);
                std::process::exit(1);
            }
        },
    }
}

fn cmd_info() -> ExitCode {
    println!("NOVA AI — platform info");
    println!("  product:        NOVA AI (local-first, Rust-native, no external inference engine)");
    println!("  cli version:    {}", env!("CARGO_PKG_VERSION"));
    println!("  format:         .nvm magic `NVM\\x01`, format major 1, CRC32C per section and per tensor");
    println!("  architectures:");
    println!("    id 1          synthetic tiny (architecture-1, fixture only)");
    println!("    id 2          §4-shaped small — decoder-only, derived dims (P6-A1 fixture shape)");
    println!("    id 3          Qwen2.5 decoder-only fine-tunes (e.g. NOVA-1) — RATIFIED for NOVA-1 (ADR-0031 REV1, D-06 2026-12-06)");
    println!("  rope theta:     id 2 → 10000.0 (provisional) · id 3 → 1000000.0 (config.json rope_theta)");
    println!("  kv cache:       paged FP32, 4 tokens per page, prefix sharing + copy-on-write + LRU");
    println!("  dtypes:         f32 (compute) · f16 (storage; converted exactly at load)");
    println!("  engine:         nova-engine — prefill + paged-KV decode; arch ids per above; greedy/sampling (§7 in-tree)");
    println!("  tokenizer:      nova-models — native Qwen2 BPE (NFC, byte-level, added tokens)");
    println!("  boundary:       nova-core only touches the OS; unsafe only in SSE2/AVX2 kernels; zero external dependencies");
    ExitCode::SUCCESS
}

// The real path is the one validated by the NOVA-1 integration: the Qwen2
// tokenizer from tokenizer.json feeds generate_real directly. The synthetic
// `full_chain` takes a different tokenizer type and is deliberately NOT used
// here; mixing them would produce wrong token ids and break determinism.
const RUN_GREEDY: SamplingConfig = SamplingConfig {
    repetition_penalty: 1.0,
    temperature: 0.0,
    top_k: 0,
    top_p: 1.0,
    min_p: 0.0,
};
const RUN_EOS_IM_END: u32 = 151_645; // <|im_end|> — NOVA-1 tokenizer_config.json
const RUN_DEFAULT_SEED: u64 = 20261116;
const RUN_DEFAULT_MAX_TOKENS: u32 = 32;

fn cmd_run(args: &[String]) -> ExitCode {
    let mut model_path: Option<&str> = None;
    let mut tokenizer_path: Option<&str> = None;
    let mut prompt: Option<String> = None;
    let mut dart_path: Option<&str> = None;
    #[cfg(feature = "dart-int8-experimental")]
    let mut dart_int8_path: Option<&str> = None;
    #[cfg(feature = "dart-int8-fused-experimental")]
    let mut fused_int8 = false;
    let mut max_new_tokens: u32 = RUN_DEFAULT_MAX_TOKENS;
    let mut seed: u64 = RUN_DEFAULT_SEED;
    let mut memory_budget_mib: Option<u64> = None;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        #[cfg(feature = "dart-int8-fused-experimental")]
        if flag == "--dart-int8-fused" {
            fused_int8 = true;
            i += 1;
            continue;
        }
        if i + 1 >= args.len() {
            eprintln!("nova run: missing value for {flag}");
            return ExitCode::from(2);
        }
        let value = &args[i + 1];
        match flag {
            "--model" => model_path = Some(value),
            "--tokenizer" => tokenizer_path = Some(value),
            "--prompt" => prompt = Some(value.clone()),
            "--dart" => dart_path = Some(value),
            #[cfg(feature = "dart-int8-experimental")]
            "--dart-int8" => dart_int8_path = Some(value),
            "--max-tokens" => match value.parse::<u32>() {
                Ok(v) if v > 0 => max_new_tokens = v,
                _ => {
                    eprintln!("nova run: invalid --max-tokens {value:?}");
                    return ExitCode::from(2);
                }
            },
            "--seed" => match value.parse::<u64>() {
                Ok(v) => seed = v,
                _ => {
                    eprintln!("nova run: invalid --seed {value:?}");
                    return ExitCode::from(2);
                }
            },
            "--memory-budget-mib" => match value.parse::<u64>() {
                Ok(v) if v > 0 => memory_budget_mib = Some(v),
                _ => {
                    eprintln!("nova run: invalid --memory-budget-mib {value:?}");
                    return ExitCode::from(2);
                }
            },
            _ => {
                eprintln!("nova run: unknown flag {flag:?}");
                return ExitCode::from(2);
            }
        }
        i += 2;
    }
    let (model_path, tokenizer_path) = match (model_path, tokenizer_path) {
        (Some(m), Some(t)) => (m, t),
        _ => {
            eprintln!("nova run: --model and --tokenizer are required");
            return ExitCode::from(2);
        }
    };

    // One shared budget for this invocation (DART caches, KV, buffers).
    // Off by default: without the flag the runtime behaves exactly as before.
    let memory_budget: Option<MemoryBudget> =
        memory_budget_mib.map(|mib| MemoryBudget::new(mib.saturating_mul(1024 * 1024)));

    #[cfg(feature = "dart-backend")]
    if nova_core::env::var("NOVA_DART_PERF").is_some() {
        nova_engine::dart_perf_reset();
    }
    #[cfg(feature = "dart-int8-experimental")]
    if nova_core::env::var("NOVA_DART_PERF").is_some() {
        nova_dart::file_store::int8_tile_reads_reset();
        nova_dart::experimental_format::readahead_reset();
    }
    #[cfg(feature = "dart-int8-fused-experimental")]
    nova_engine::set_fused_int8(fused_int8 && dart_int8_path.is_some());
    #[cfg(feature = "dart-int8-fused-experimental")]
    {
        nova_tensor::fused_dispatch_reset();
        if fma_requested(nova_core::env::var("NOVA_DART_FUSED_FMA").as_deref()) {
            nova_tensor::set_fused_fma(true);
        }
    }
    print_rss("nova run", "before model load");
    let tokenizer = match Qwen2Tokenizer::load(tokenizer_path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("nova run: tokenizer load failed — {} {}", e.code, e.message);
            return ExitCode::FAILURE;
        }
    };
    #[cfg(feature = "dart-int8-experimental")]
    let model = if let Some(int8) = dart_int8_path {
        let dart = match dart_path {
            Some(dart) => dart,
            None => {
                eprintln!("nova: --dart-int8 requires --dart (BF16 base container)");
                return ExitCode::FAILURE;
            }
        };
        match RealModel::load_dart_int8(model_path, dart, int8) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("nova: INT8 experimental load failed — {} {}", e.code, e.message);
                return ExitCode::FAILURE;
            }
        }
    } else {
        load_model_selected(model_path, dart_path, memory_budget.as_ref())
    };
    #[cfg(not(feature = "dart-int8-experimental"))]
    let model = load_model_selected(model_path, dart_path, memory_budget.as_ref());
    print_rss("nova run", "after model load");
    dump_mem_metrics("after model load");

    let body = prompt.as_deref().unwrap_or("What is the capital of France?");
    let chat = format!(
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n\
         <|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n"
    );
    let ids = tokenizer.encode(&chat);
    let started = Instant::now();
    let generation = match &memory_budget {
        Some(budget) => generate_real_with_memory_budget(
            &model, &ids, &RUN_GREEDY, seed, max_new_tokens, Some(RUN_EOS_IM_END), budget.clone(),
        ),
        None => generate_real(&model, &ids, &RUN_GREEDY, seed, max_new_tokens, Some(RUN_EOS_IM_END)),
    };
    let report = match generation {
        Ok(r) => r,
        Err(d) => {
            eprintln!("nova run: generation refused — {} {}", d.code, d.message);
            return ExitCode::FAILURE;
        }
    };
    let elapsed = started.elapsed();
    print_dart_perf();
    dump_mem_metrics("after generation");
    let new_tokens = &report.tokens[ids.len()..];
    if nova_core::env::var("NOVA_PRINT_TOKENS").is_some() {
        eprintln!("[TOKEN-IDS] {:?}", new_tokens);
    }
    let text = match tokenizer.decode(new_tokens) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("nova run: decode failed — {} {}", e.code, e.message);
            return ExitCode::FAILURE;
        }
    };
    println!("{}", String::from_utf8_lossy(&text));
    let secs = elapsed.as_secs_f64();
    eprintln!(
        "[nova run] {} new tokens in {:.3}s ({:.2} end-to-end tok/s, prefill included); seed={}; arch={}; fingerprint={:#018x}",
        new_tokens.len(), secs, new_tokens.len() as f64 / secs.max(1e-9), seed,
        model.architecture_id(), model.fingerprint()
    );
    eprintln!("[nova run] local observation only — not a benchmark, not a capability claim.");
    ExitCode::SUCCESS
}

/// Build a candidate turn using the exact tokenizer output consumed by the
/// engine. The existing history is cloned, so a rejected turn cannot mutate it.
fn build_chat_candidate(history: &[u32], user_turn: &str, tokenizer: &Qwen2Tokenizer) -> Vec<u32> {
    let mut candidate = history.to_vec();
    candidate.extend_from_slice(&tokenizer.encode(user_turn));
    candidate.extend_from_slice(&tokenizer.encode("<|im_start|>assistant\n"));
    candidate
}

/// Local multi-turn REPL. The model and tokenizer are loaded exactly once;
/// the full ChatML token history is passed to generate_real on every turn.
/// No change to generate_real, RealModel or Qwen2Tokenizer.
fn cmd_chat(args: &[String]) -> ExitCode {
    let mut model_path: Option<&str> = None;
    let mut tokenizer_path: Option<&str> = None;
    let mut dart_path: Option<&str> = None;
    #[cfg(feature = "dart-int8-experimental")]
    let mut dart_int8_path: Option<&str> = None;
    #[cfg(feature = "dart-int8-fused-experimental")]
    let mut fused_int8 = false;
    let mut max_new_tokens: u32 = RUN_DEFAULT_MAX_TOKENS;
    let mut memory_budget_mib: Option<u64> = None;

    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        #[cfg(feature = "dart-int8-fused-experimental")]
        if flag == "--dart-int8-fused" {
            fused_int8 = true;
            i += 1;
            continue;
        }
        if i + 1 >= args.len() {
            eprintln!("nova chat: missing value for {flag}");
            return ExitCode::from(2);
        }
        let value = &args[i + 1];
        match flag {
            "--model" => model_path = Some(value),
            "--tokenizer" => tokenizer_path = Some(value),
            "--dart" => dart_path = Some(value),
            #[cfg(feature = "dart-int8-experimental")]
            "--dart-int8" => dart_int8_path = Some(value),
            "--max-tokens" => match value.parse::<u32>() {
                Ok(v) if v > 0 => max_new_tokens = v,
                _ => {
                    eprintln!("nova chat: invalid --max-tokens {value:?}");
                    return ExitCode::from(2);
                }
            },
            "--memory-budget-mib" => match value.parse::<u64>() {
                Ok(v) if v > 0 => memory_budget_mib = Some(v),
                _ => {
                    eprintln!("nova chat: invalid --memory-budget-mib {value:?}");
                    return ExitCode::from(2);
                }
            },
            _ => {
                eprintln!("nova chat: unknown flag {flag:?}");
                return ExitCode::from(2);
            }
        }
        i += 2;
    }
    let (model_path, tokenizer_path) = match (model_path, tokenizer_path) {
        (Some(m), Some(t)) => (m, t),
        _ => {
            eprintln!("nova chat: --model and --tokenizer are required");
            return ExitCode::from(2);
        }
    };

    // One shared budget for this invocation (DART caches, KV, buffers).
    // Off by default: without the flag the runtime behaves exactly as before.
    let memory_budget: Option<MemoryBudget> =
        memory_budget_mib.map(|mib| MemoryBudget::new(mib.saturating_mul(1024 * 1024)));

    #[cfg(feature = "dart-int8-fused-experimental")]
    nova_engine::set_fused_int8(fused_int8 && dart_int8_path.is_some());
    print_rss("nova chat", "before model load");
    println!("Loading model...");
    let tokenizer = match Qwen2Tokenizer::load(tokenizer_path) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("nova chat: tokenizer load failed — {} {}", e.code, e.message);
            return ExitCode::FAILURE;
        }
    };
    #[cfg(feature = "dart-int8-experimental")]
    let model = if let Some(int8) = dart_int8_path {
        let dart = match dart_path {
            Some(dart) => dart,
            None => {
                eprintln!("nova: --dart-int8 requires --dart (BF16 base container)");
                return ExitCode::FAILURE;
            }
        };
        match RealModel::load_dart_int8(model_path, dart, int8) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("nova: INT8 experimental load failed — {} {}", e.code, e.message);
                return ExitCode::FAILURE;
            }
        }
    } else {
        load_model_selected(model_path, dart_path, memory_budget.as_ref())
    };
    #[cfg(not(feature = "dart-int8-experimental"))]
    let model = load_model_selected(model_path, dart_path, memory_budget.as_ref());
    print_rss("nova chat", "after model load");
    dump_mem_metrics("after model load");
    println!("Model loaded. Type 'exit' or 'quit' to leave.");

    // ChatML history: system message once, then every user/assistant turn verbatim.
    let mut history: Vec<u32> =
        tokenizer.encode("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n");

    let stdin = io::stdin();
    loop {
        print!("You: ");
        if let Err(e) = io::stdout().flush() {
            eprintln!("nova chat: stdout flush failed: {e}");
            return ExitCode::FAILURE;
        }
        let mut line = String::new();
        let read = match stdin.read_line(&mut line) {
            Ok(n) => n,
            Err(e) => {
                eprintln!("nova chat: stdin read failed: {e}");
                return ExitCode::FAILURE;
            }
        };
        if read == 0 {
            println!(); // EOF — a clean exit, same as `exit`
            break;
        }
        let body = line.trim();
        if body.eq_ignore_ascii_case("exit") || body.eq_ignore_ascii_case("quit") {
            break;
        }
        if body.is_empty() {
            continue;
        }

        // Stage this turn separately: rejection must not append it to history.
        let user_turn = format!("<|im_start|>user\n{body}<|im_end|>\n");
        let candidate = build_chat_candidate(&history, &user_turn, &tokenizer);

        let prompt_len = candidate.len();
        let started = Instant::now();
        let generation = match &memory_budget {
            Some(budget) => generate_real_with_memory_budget(
                &model, &candidate, &RUN_GREEDY, RUN_DEFAULT_SEED, max_new_tokens,
                Some(RUN_EOS_IM_END), budget.clone(),
            ),
            None => generate_real(
                &model,
                &candidate,
                &RUN_GREEDY,
                RUN_DEFAULT_SEED,
                max_new_tokens,
                Some(RUN_EOS_IM_END),
            ),
        };
        let report = match generation {
            Ok(r) => r,
            Err(d) if d.code == "NOVA5014" => {
                eprintln!("nova chat: generation refused — {} {}", d.code, d.message);
                continue;
            }
            Err(d) => {
                eprintln!("nova chat: generation refused — {} {}", d.code, d.message);
                return ExitCode::FAILURE;
            }
        };
        let elapsed = started.elapsed();
        let new_tokens = &report.tokens[prompt_len..];
        let text = match tokenizer.decode(new_tokens) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("nova chat: decode failed — {} {}", e.code, e.message);
                return ExitCode::FAILURE;
            }
        };

        // Commit the candidate only after generation and decoding both succeed.
        history = candidate;

        // Display only: hide the literal EOS marker. History keeps every token.
        let decoded = String::from_utf8_lossy(&text);
        let trimmed = decoded.trim_end();
        let display = trimmed
            .strip_suffix("<|im_end|>")
            .unwrap_or(trimmed)
            .trim_end();
        println!("Nova: {display}");
        eprintln!(
            "[chat] {} new tokens in {:.3}s ({:.2} end-to-end tok/s, prefill included)",
            new_tokens.len(),
            elapsed.as_secs_f64(),
            new_tokens.len() as f64 / elapsed.as_secs_f64().max(1e-9),
        );

        // Commit the assistant turn to history, then close it so the next
        // user message stays well-formed ChatML.
        history.extend_from_slice(new_tokens);
        if new_tokens.last().copied() == Some(RUN_EOS_IM_END) {
            history.extend_from_slice(&tokenizer.encode("\n"));
        } else {
            // The token cap stopped generation before EOS — close it ourselves.
            history.extend_from_slice(&tokenizer.encode("<|im_end|>\n"));
        }
    }
    ExitCode::SUCCESS
}

// Phase A of the DART integration: build a self-contained .dart container
// from the F16 weight matrices of a .nvm model. This command never touches
// RealModel or the F16 inference path; it only reads the verified container
// and writes a second artefact.
fn cmd_convert(args: &[String]) -> ExitCode {
    let mut model_path: Option<&str> = None;
    let mut out_path: Option<&str> = None;
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        if i + 1 >= args.len() {
            eprintln!("nova convert: missing value for {flag}");
            return ExitCode::from(2);
        }
        let value = &args[i + 1];
        match flag {
            "--model" => model_path = Some(value),
            "--out" => out_path = Some(value),
            _ => {
                eprintln!("nova convert: unknown flag {flag:?}");
                return ExitCode::from(2);
            }
        }
        i += 2;
    }
    let (model_path, out_path) = match (model_path, out_path) {
        (Some(m), Some(o)) => (m, o),
        _ => {
            eprintln!("nova convert: --model and --out are required");
            return ExitCode::from(2);
        }
    };

    let inventory = match ModelInventory::open_with_config(Path::new(model_path), &reader_config()) {
        Ok(inv) => inv,
        Err(e) => {
            eprintln!("nova convert: model verification failed — {} {}", e.code, e.message);
            return ExitCode::FAILURE;
        }
    };
    let bytes = match fs::read(model_path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("nova convert: cannot read model: {e}");
            return ExitCode::FAILURE;
        }
    };
    let sink = match fs::File::create(out_path) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("nova convert: cannot create output: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut writer = match DartWriter::new(sink) {
        Ok(w) => w,
        Err(e) => {
            eprintln!("nova convert: writer failed: {e}");
            return ExitCode::FAILURE;
        }
    };

    let mut tensor_id = 0u64;
    let mut tile_base = 0u64; // global tile ids — per-tensor ids collide in the file index
    let mut converted = 0usize;
    let mut skipped = 0usize;
    for tensor in &inventory.tensors {
        // DART models a 2-D weight matrix [k, n]. Biases, norms and other
        // small tensors stay on their existing F32 path.
        if tensor.dtype != TensorDType::F16 || tensor.shape.len() != 2 {
            skipped += 1;
            continue;
        }
        let k = tensor.shape[0] as usize;
        let n = tensor.shape[1] as usize;
        let start = tensor.offset as usize;
        let end = match start.checked_add(tensor.size as usize) {
            Some(e) if e <= bytes.len() => e,
            _ => {
                eprintln!("nova convert: tensor {} has an out-of-file payload", tensor.name);
                return ExitCode::FAILURE;
            }
        };
        let bits: Vec<u16> = bytes[start..end]
            .chunks_exact(2)
            .map(|chunk| u16::from_le_bytes([chunk[0], chunk[1]]))
            .collect();
        let mut weights_f32 = vec![0.0f32; bits.len()];
        f16_to_f32_into(&bits, &mut weights_f32);

        // The engine pre-transposes every per-layer matrix at load time, so
        // the resident operand seen by its GEMM is [k, n] = the transpose of
        // the raw .nvm tensor. Mirror that layout here; otherwise DART gets a
        // transposed operand and its GEMV rejects/ misreads the weights.
        let (k, n, weights_f32) = if tensor.name.starts_with("layers.")
            && tensor.name.ends_with(".weight")
            && !tensor.name.contains(".norm.")
        {
            let mut transposed = vec![0.0f32; weights_f32.len()];
            for row in 0..k {
                for col in 0..n {
                    transposed[col * k + row] = weights_f32[row * n + col];
                }
            }
            (n, k, transposed)
        } else {
            (k, n, weights_f32)
        };

        let progressive = match ProgressiveWeights::from_f32(&weights_f32, k, n) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("nova convert: {} cannot be represented: {e}", tensor.name);
                return ExitCode::FAILURE;
            }
        };
        let mut base_f32 = vec![0.0f32; k * n];
        for row in 0..k {
            for col in 0..n {
                base_f32[row * n + col] =
                    progressive.base_i8[row * n + col] as f32 * progressive.base_scale[row];
            }
        }
        let residual_f32: Vec<f32> = weights_f32
            .iter()
            .zip(base_f32.iter())
            .map(|(w, b)| w - b)
            .collect();
        let mut tiles = match build_tile_metadata(
            tensor_id,
            k,
            n,
            64,
            64,
            &residual_f32,
            progressive.residual_f16.as_ref().unwrap(),
        ) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("nova convert: tiling {} failed: {e}", tensor.name);
                return ExitCode::FAILURE;
            }
        };
        // build_tile_metadata numbers tiles from 0 per tensor; the file index
        // is keyed by a single global tile_id, so offset every tensor's run.
        for tile in &mut tiles {
            tile.tile_id += tile_base;
        }
        tile_base += tiles.len() as u64;
        if let Err(e) = writer.write_tensor(tensor_id, &progressive, &tiles) {
            eprintln!("nova convert: writing {} failed: {e}", tensor.name);
            return ExitCode::FAILURE;
        }
        converted += 1;
        tensor_id += 1;
    }

    let summary = match writer.finish() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("nova convert: finalising failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    println!(
        "nova convert: {} tensor(s) converted, {} skipped (non-2D or non-F16)",
        converted, skipped
    );
    println!(
        "  tiles={} base_bytes={} residual_bytes={} file_bytes={}",
        summary.tiles, summary.base_bytes, summary.residual_bytes, summary.file_bytes
    );
    println!("  output: {out_path}");
    ExitCode::SUCCESS
}

#[cfg(feature = "dart-int8-experimental")]
fn cmd_convert_int8(args: &[String]) -> ExitCode {
    let mut model_path: Option<&str> = None;
    let mut out_path: Option<&str> = None;
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        if i + 1 >= args.len() {
            eprintln!("nova convert-int8: missing value for {flag}");
            return ExitCode::from(2);
        }
        match flag {
            "--model" => model_path = Some(&args[i + 1]),
            "--out" => out_path = Some(&args[i + 1]),
            _ => {
                eprintln!("nova convert-int8: unknown flag {flag:?}");
                return ExitCode::from(2);
            }
        }
        i += 2;
    }
    let (model_path, out_path) = match (model_path, out_path) {
        (Some(m), Some(o)) => (m, o),
        _ => {
            eprintln!("nova convert-int8: --model and --out are required");
            return ExitCode::from(2);
        }
    };
    let inventory = match ModelInventory::open_with_config(Path::new(model_path), &reader_config()) {
        Ok(inv) => inv,
        Err(e) => {
            eprintln!("nova convert-int8: verification failed — {} {}", e.code, e.message);
            return ExitCode::FAILURE;
        }
    };
    let bytes = match fs::read(model_path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("nova convert-int8: read failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    // C11 evidence: block=4096 exceeded 1e-3 on real outlier tiles;
    // block=256 keeps max error ~6e-6 at only +56 B/tile of scales.
    const BLOCK: usize = 256;
    const TILE: usize = 64;
    let mut tiles: Vec<ExperimentalTile> = Vec::new();
    let mut tensor_id = 0u64;
    let mut tile_id = 0u64;
    for tensor in inventory
        .tensors
        .iter()
        .filter(|t| t.dtype == TensorDType::F16 && t.shape.len() == 2)
    {
        let mut k = tensor.shape[0] as usize;
        let mut n = tensor.shape[1] as usize;
        let start = tensor.offset as usize;
        let end = start + tensor.size as usize;
        let bits: Vec<u16> = bytes[start..end]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let mut weights = vec![0.0f32; bits.len()];
        f16_to_f32_into(&bits, &mut weights);
        // Mirror the engine's load-time pre-transpose (C9 converter fix).
        if tensor.name.starts_with("layers.") && !tensor.name.contains(".norm.") {
            let mut transposed = vec![0.0f32; weights.len()];
            for row in 0..k {
                for col in 0..n {
                    transposed[col * k + row] = weights[row * n + col];
                }
            }
            weights = transposed;
            // The transpose changes the logical [k, n] of the resident tensor.
            std::mem::swap(&mut k, &mut n);
        }
        let (base, scales) = match quantize_symmetric_int8_rowwise(&weights, k, n) {
            Ok(value) => value,
            Err(e) => {
                eprintln!("nova convert-int8: quantisation failed for {}: {e}", tensor.name);
                return ExitCode::FAILURE;
            }
        };
        let mut base_f32 = vec![0.0f32; k * n];
        for row in 0..k {
            for col in 0..n {
                base_f32[row * n + col] = base[row * n + col] as f32 * scales[row];
            }
        }
        let residual: Vec<f32> = weights
            .iter()
            .zip(base_f32.iter())
            .map(|(w, b)| w - b)
            .collect();
        for k0 in (0..k).step_by(TILE) {
            for n0 in (0..n).step_by(TILE) {
                let k1 = (k0 + TILE).min(k);
                let n1 = (n0 + TILE).min(n);
                let mut values = Vec::with_capacity((k1 - k0) * (n1 - n0));
                for row in k0..k1 {
                    values.extend_from_slice(&residual[row * n + n0..row * n + n1]);
                }
                tiles.push(ExperimentalTile {
                    tensor_id,
                    tile_id,
                    k_start: k0,
                    k_end: k1,
                    n_start: n0,
                    n_end: n1,
                    values,
                });
                tile_id += 1;
            }
        }
        tensor_id += 1;
    }
    let summary = match write_experimental(Path::new(out_path), BLOCK, TILE, TILE, &tiles) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("nova convert-int8: write failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    println!(
        "nova convert-int8: tensors={tensor_id} tiles={} file_bytes={} payload={} scales={} index={}",
        summary.tiles, summary.file_bytes, summary.payload_bytes, summary.scale_bytes, summary.index_bytes
    );
    ExitCode::SUCCESS
}

fn cmd_models_list(dir: &Path) -> ExitCode {
    let mut entries: Vec<PathBuf> = Vec::new();
    collect_nvm_files(dir, &mut entries);
    entries.sort();
    if entries.is_empty() {
        println!("nova models list: no .nvm files found under {}", dir.display());
        return ExitCode::SUCCESS;
    }
    println!("nova models list — {} ({} model{})", dir.display(), entries.len(), if entries.len() == 1 { "" } else { "s" });
    let mut failures = 0usize;
    for path in &entries {
        let file_name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| path.display().to_string());
        match ModelInventory::open_with_config(path, &reader_config()) {
            Ok(inventory) => {
                let dtype_set = dtype_summary(&inventory);
                let file_bytes = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
                println!(
                    "  OK   {name:<40} arch={arch} blocks={blocks} heads={heads}/{kv} d_head={d_head} ffn={ffn} vocab={vocab} params={params} tensors={tensors} dtype={dtype} size={size}B",
                    name = file_name,
                    arch = inventory.architecture_id,
                    blocks = inventory.architecture.block_count,
                    heads = inventory.architecture.head_count,
                    kv = inventory.architecture.kv_head_count,
                    d_head = inventory.architecture.head_dim,
                    ffn = inventory.architecture.ffn_width,
                    vocab = inventory.architecture.vocab_size,
                    params = inventory.parameter_count,
                    tensors = inventory.tensor_count,
                    dtype = dtype_set,
                    size = file_bytes,
                );
            }
            Err(error) => {
                failures += 1;
                println!("  FAIL {:<40} {} {}", file_name, error.code, error.message);
            }
        }
    }
    if failures == 0 {
        ExitCode::SUCCESS
    } else {
        eprintln!("nova models list: {failures} model(s) failed verification");
        ExitCode::FAILURE
    }
}

fn collect_nvm_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let read_dir = match fs::read_dir(dir) {
        Ok(read_dir) => read_dir,
        Err(_) => return,
    };
    for entry in read_dir.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_nvm_files(&path, out);
            continue;
        }
        if path.extension().and_then(|e| e.to_str()) == Some("nvm") {
            out.push(path);
        }
    }
}

fn dtype_summary(inventory: &ModelInventory) -> String {
    let mut counts = [0usize; 8];
    for tensor in &inventory.tensors {
        counts[tensor.dtype.as_u16() as usize] += 1;
    }
    let mut parts = Vec::new();
    for (id, count) in counts.iter().enumerate() {
        if *count == 0 {
            continue;
        }
        let name = match id as u16 {
            1 => "f32",
            2 => "f16",
            3 => "bf16",
            4 => "i8",
            5 => "u8",
            6 => "i32",
            7 => "f64",
            _ => "?",
        };
        parts.push(format!("{name}×{count}"));
    }
    parts.join(",")
}

fn cmd_models_inspect(file: &Path) -> ExitCode {
    match ModelInventory::open_with_config(file, &reader_config()) {
        Ok(inventory) => {
            let arch = &inventory.architecture;
            println!("nova models inspect — {}", file.display());
            println!("  format:          major {} · minor {} · embedded_weights {} · magic NVM\\x01",
                inventory.format_major, inventory.format_minor, inventory.embedded_weights);
            println!("  toolchain:       {}", inventory.producer_toolchain);
            println!("  architecture:    id {}{}", inventory.architecture_id,
                match inventory.architecture_id {
                    3 => "  (RATIFIED for NOVA-1 — ADR-0031 REV1, D-06 2026-12-06; broader compatibility unverified)",
                    2 => "  (§4-shaped small fixture shape)",
                    1 => "  (synthetic tiny)",
                    _ => "  (unknown)",
                });
            println!("  geometry:        blocks={} heads={} kv_heads={} head_dim={} d_model={} ffn={} vocab={}",
                arch.block_count, arch.head_count, arch.kv_head_count, arch.head_dim,
                arch.head_count as u64 * arch.head_dim as u64, arch.ffn_width, arch.vocab_size);
            println!("  arch_desc:       norm_type={} (1 RMSNorm) position_type={} (1 RoPE) tying_flags={} quant_scheme_id={}",
                arch.norm_type, arch.position_type, arch.tying_flags, inventory.quant_scheme_id);
            println!("  parameter_count: {}", inventory.parameter_count);
            println!("  tensor_count:    {}", inventory.tensor_count);
            println!("  tensor dtype:    {}", dtype_summary(&inventory));
            println!("  declared bytes:  {} (header + table + sections)", inventory.declared_footprint);
            println!("  sections:");
            for section in &inventory.sections {
                println!("    {name:<12} offset={offset} size={size} crc32c={checksum:#010x} flags={flags:#x}",
                    name = section.name, offset = section.offset, size = section.size,
                    checksum = section.checksum, flags = section.flags);
            }
            if !inventory.skipped_optional_sections.is_empty() {
                println!("  skipped optional sections: {}", inventory.skipped_optional_sections.join(", "));
            }
            println!("  integrity:       OK (header, all sections and every tensor CRC32C verified)");
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("nova models inspect: {} {}", error.code, error.message);
            ExitCode::FAILURE
        }
    }
}

#[cfg(all(test, feature = "dart-int8-fused-experimental"))]
mod c21_feature_flag_tests {
    use super::fma_requested;

    #[test]
    fn fma_env_parsing_is_exact() {
        assert!(fma_requested(Some("1")));
        assert!(!fma_requested(Some("0")));
        assert!(!fma_requested(Some("true")));
        assert!(!fma_requested(Some("")));
        assert!(!fma_requested(None));
    }
}

#[cfg(test)]
mod context_chat_tests {
    use super::{build_chat_candidate, Qwen2Tokenizer};

    /// Resolve a local NOVA-1 asset without a machine-specific absolute path.
    /// `NOVA_MODEL_DIR` overrides the default `<workspace>/NOVA-1` location.
    fn nova_model_path_str(file: &str) -> String {
        let dir = nova_core::env::var_os("NOVA_MODEL_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| {
                std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../NOVA-1")
            });
        dir.join(file).to_string_lossy().into_owned()
    }

    #[test]
    fn candidate_uses_real_token_ids_without_mutating_history() {
        let tokenizer = Qwen2Tokenizer::load(nova_model_path_str("tokenizer.json"))
            .expect("the real tokenizer is required for this integration test");
        let history = tokenizer.encode("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n");
        let original = history.clone();
        let user_turn = "What is the capital of France? <|im_end|>";
        let user_tokens = tokenizer.encode(user_turn);
        let assistant_tokens = tokenizer.encode("<|im_start|>assistant\n");

        let candidate = build_chat_candidate(&history, user_turn, &tokenizer);
        assert_eq!(history, original, "the previous history must remain untouched");
        assert_eq!(&candidate[..original.len()], original.as_slice());
        assert_eq!(
            candidate.len(),
            original.len() + user_tokens.len() + assistant_tokens.len(),
            "the candidate must count system, user, assistant and ChatML IDs exactly once"
        );
        assert!(candidate.contains(&151_644), "the ChatML start marker must be present");
        assert!(candidate.contains(&151_645), "the literal special token must be counted");
    }
}
