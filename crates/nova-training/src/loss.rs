//! Cross-entropy through the log-sum-exp trick.
//!
//! `logits (T×V)` row-major, `targets (T)`. The loss is the mean over the
//! rows; the gradient is `(softmax(logits) − one_hot) / T` — flat, no
//! reshaping anywhere. Everything is plain `f32` with sequential
//! reductions, matching the rest of the training path.

/// `(loss, dlogits)` for the mean cross-entropy over `T` rows.
///
/// The log-sum-exp trick keeps the arithmetic in range: `logsumexp(v) =
/// max + log(sum(exp(v − max)))`. The result is finite for any `f32` input
/// vector whose `exp(v − max)` does not overflow — which it cannot in this
/// domain (arguments are ≤ 0).
pub(crate) fn cross_entropy_with_logits(
    logits: &[f32],
    targets: &[u32],
    rows: usize,
    vocab: usize,
) -> (f32, Vec<f32>) {
    assert_eq!(logits.len(), rows * vocab, "logits shape");
    assert_eq!(targets.len(), rows, "targets shape");
    let mut grad = vec![0.0f32; logits.len()];
    let mut total = 0.0f32;
    for row in 0..rows {
        let slice = &logits[row * vocab..(row + 1) * vocab];
        let maximum = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for &v in slice {
            sum += (v - maximum).exp();
        }
        let log_sum_exp = maximum + sum.ln();
        let target = targets[row] as usize;
        total += log_sum_exp - slice[target];
        // softmax(logits) − one_hot, scaled by 1/T at the end (mean over rows).
        for col in 0..vocab {
            let p = (slice[col] - maximum).exp() / sum;
            grad[row * vocab + col] = p / rows as f32;
        }
        grad[row * vocab + target] -= 1.0 / rows as f32;
    }
    (total / rows as f32, grad)
}
