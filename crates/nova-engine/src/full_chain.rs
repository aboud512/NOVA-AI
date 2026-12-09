//! The full chain — Phase 6, unit P6-A6 (Addendum to Phase 6, 2026-11-14).
//!
//! **bytes → native BPE encode → `generate_real` → decode of the generated
//! ids.** A path sample over the §4-shaped random fixture and the native
//! byte-level BPE tokenizer (`nova-models`). The weights are **random** —
//! the output bytes are not text anyone should read; no capability is
//! claimed and nothing here is a measurement.
//!
//! # The contract
//!
//! ```text
//! ids          = tokenizer.encode(bytes)          # native byte-level BPE; total, lossless
//! eos_id       = tokenizer.specials()               # not read from the registry by name alone —
//!                .iter()                           # the special named "<eos>", exactly one match
//!                .find(|s| s.name == "<eos>")       # expected; a missing special means no stop
//!                .map(|s| s.id)
//! report       = generate_real(model, &ids, cfg, seed, max_new_tokens, eos_id)
//! generated    = report.tokens[ids.len()..]
//! output_bytes = tokenizer.decode(&generated)
//! ```
//!
//! EOS is derived **from the tokenizer's special-token table at call
//! time** — it is never a hand-written id. A tokenizer without a `<eos>`
//! special yields `eos_id = None`: no stop, generation runs to
//! `max_new_tokens`. A prompt that contains the EOS id does not stop
//! generation; the stop applies only to tokens sampled by the decoder
//! (see `real_generate`). There is no other stop condition and no
//! fallback anywhere in this chain: a stage that fails refuses with its
//! own registered code (`NOVA2104` / `NOVA2002` / `NOVA8015` / …) — never
//! an invented one.
//!
//! # What this is not
//!
//! Not a model, not a deployment, not a measurement, not a capability.
//! `ChainReport` records the exact bytes the chain saw and produced — it
//! is an artefact description, never published as a quality metric.

use nova_errors::Diagnostic;
use nova_models::Tokenizer;
use nova_models::FormatError;

fn format_error_to_diagnostic(error: FormatError) -> Diagnostic {
    Diagnostic::new(error.code, error.message)
}

use crate::real_generate::{RealGenerationReport, generate_real};
use crate::real_forward::RealModel;
use crate::sample::SamplingConfig;

/// The outcome of one full chain run. **An artefact description — never a
/// quality metric, never a measurement.**
#[derive(Debug, Clone)]
pub struct ChainReport {
    /// The raw bytes the chain consumed, verbatim.
    pub input_bytes: Vec<u8>,
    /// The token ids from `tokenizer.encode(input_bytes)`.
    pub input_ids: Vec<u32>,
    /// The token ids the decoder emitted (prompt excluded; the EOS token,
    /// if any, is the last element).
    pub generated_ids: Vec<u32>,
    /// `tokenizer.decode(generated_ids)` — the bytes of the generated part
    /// only, never the input.
    pub output_bytes: Vec<u8>,
    /// The generation report (counters only).
    pub report: RealGenerationReport,
}

/// Run the full chain: encode → generate (with EOS stop when the
/// tokenizer declares one) → decode.
///
/// `bytes` must encode to at least one token; an empty input refuses with
/// `NOVA2002` (from the empty prompt). Out-of-range token ids cannot be
/// produced by encoding. Decode failures (vocab bounds) refuse with
/// `NOVA8015`.
pub fn full_chain(
    model: &RealModel,
    tokenizer: &Tokenizer,
    bytes: &[u8],
    cfg: &SamplingConfig,
    seed: u64,
    max_new_tokens: u32,
) -> Result<ChainReport, Diagnostic> {
    // --- 1) encode (infallible, total) ---
    let input_ids = tokenizer.encode(bytes);

    // --- 2) EOS from the tokenizer's special-token table (never hand-written) ---
    let eos_id = tokenizer.specials().iter().find(|s| s.name == "<eos>").map(|s| s.id);

    // --- 3) generate (prompt passes through verbatim) ---
    let report = generate_real(model, &input_ids, cfg, seed, max_new_tokens, eos_id)?;

    // --- 4) decode the generated ids only ---
    let generated_ids = report.tokens[input_ids.len()..].to_vec();
    let output_bytes = tokenizer.decode(&generated_ids).map_err(format_error_to_diagnostic)?;

    Ok(ChainReport {
        input_bytes: bytes.to_vec(),
        input_ids,
        generated_ids,
        output_bytes,
        report,
    })
}
