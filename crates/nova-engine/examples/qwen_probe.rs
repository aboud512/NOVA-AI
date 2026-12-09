//! **Local, one-shot smoke probe for the NOVA-1 Qwen2.5-1.5B weights in
//! `.nvm`.** Local observation on one host only; never published; never a
//! capability claim. Memory honesty note: the host has 16 GB RAM shared with
//! a desktop; if the load fails with an allocation error, that is recorded
//! and reported — the probe never retries blindly.
//!
//! What it does:
//! * loads `NOVA-1/model.nvm` via `RealModel::load` (two-pass streaming);
//! * prints the architecture id recorded at load, fingerprint, vocab, peak RSS;
//! * runs `forward` on a short probe id sequence and reports logits
//!   statistics (min/max/mean, NaN/Inf count) and the top-5 next-token ids;
//! * cross-checks the dispatched path against `forward_scalar_reference` at
//!   T=1 — max absolute difference and argmax agreement (the gemm K-block
//!   width is 256; hidden = 1536, so last-ulp divergence is expected and is
//!   reported, not hidden);
//! * prints elapsed times. Nothing is written to disk.

use std::time::Instant;

use nova_engine::RealModel;

fn rss_bytes() -> Option<u64> {
    nova_core::procfs::vmrss_bytes()
}

fn finite_stats(logits: &[f32]) -> (f32, f32, f32, usize) {
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    let mut sum = 0.0f64;
    let mut non_finite = 0usize;
    for &value in logits {
        if value.is_finite() {
            if value < min {
                min = value;
            }
            if value > max {
                max = value;
            }
            sum += value as f64;
        } else {
            non_finite += 1;
        }
    }
    (min, max, (sum / logits.len() as f64) as f32, non_finite)
}

fn top5(logits: &[f32]) -> Vec<(usize, f32)> {
    let mut indices: Vec<usize> = (0..logits.len()).collect();
    indices.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal));
    indices.truncate(5);
    indices.into_iter().map(|i| (i, logits[i])).collect()
}

fn argmax(logits: &[f32]) -> usize {
    let mut best = 0usize;
    for i in 1..logits.len() {
        if logits[i] > logits[best] {
            best = i;
        }
    }
    best
}

fn main() {
    let model_path = std::env::args().nth(1).unwrap_or_else(|| "NOVA-1/model.nvm".to_string());

    let rss_before = rss_bytes().unwrap_or(0);
    let started = Instant::now();
    let model = RealModel::load(&model_path).expect("NOVA-1/model.nvm loads");
    let load_elapsed = started.elapsed();
    let rss_after_load = rss_bytes().unwrap_or(0);

    println!("qwen_probe — local one-shot smoke probe (never published)");
    println!("load:                    {load_elapsed:.1?}");
    println!("rss before load:         {rss_before} bytes");
    println!("rss after load:          {rss_after_load} bytes");
    println!("weights fingerprint:     {:#018x}", model.fingerprint());
    println!("architecture id:         {}", model.architecture_id());
    println!("vocab:                   {} (tied embedding serves the LM head)", model.vocab_size());

    // ---- dispatched forward on a short probe sequence ------------------------
    let ids = [151644u32, 9707, 11, 785]; // arbitrary in-vocabulary ids; semantics irrelevant here
    let forward_started = Instant::now();
    let logits = model.forward(&ids).expect("forward succeeds");
    let forward_elapsed = forward_started.elapsed();
    let (min, max, mean, non_finite) = finite_stats(&logits);
    println!("forward(T={}):            {forward_elapsed:.1?}", ids.len());
    println!("logits[{0}] = min {min:.4} max {max:.4} mean {mean:.4} non-finite {non_finite}", logits.len());
    let last = &logits[(ids.len() - 1) * model.vocab_size()..ids.len() * model.vocab_size()];
    println!("top-5 next-token ids:    {:?}", top5(last));

    // ---- dispatched vs scalar reference at T=1 --------------------------------
    let one = [151644u32];
    let dispatched_started = Instant::now();
    let dispatched = model.forward(&one).expect("dispatched forward succeeds");
    let dispatched_elapsed = dispatched_started.elapsed();
    let scalar_started = Instant::now();
    let scalar = model.forward_scalar_reference(&one).expect("scalar reference succeeds");
    let scalar_elapsed = scalar_started.elapsed();
    let mut max_abs_diff = 0.0f32;
    let mut sum_abs_diff = 0.0f64;
    for (d, s) in dispatched.iter().zip(scalar.iter()) {
        let diff = (d - s).abs();
        if diff > max_abs_diff {
            max_abs_diff = diff;
        }
        sum_abs_diff += diff as f64;
    }
    println!("dispatched forward T=1:   {dispatched_elapsed:.1?}");
    println!("scalar reference T=1:     {scalar_elapsed:.1?}");
    println!("max abs diff:            {max_abs_diff:.6e}");
    println!("mean abs diff:           {:.6e}", sum_abs_diff / dispatched.len() as f64);
    println!("argmax dispatched:       {}", argmax(&dispatched));
    println!("argmax scalar reference: {}", argmax(&scalar));
    println!("argmax agreement:        {}", argmax(&dispatched) == argmax(&scalar));

    let rss_final = rss_bytes().unwrap_or(0);
    println!("rss final:               {rss_final} bytes");
    println!("caveats:                 local observation on one host; no benchmark; no capability claim; nothing is published");
}
