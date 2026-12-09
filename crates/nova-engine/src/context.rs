//! Runtime context-window policy shared by the real forward and generation paths.
//!
//! The authoritative NOVA-1 limit is 32,768 token positions. Smaller
//! architecture-specific limits are respected when they are part of the model
//! contract (the ID-2 fixture declares 64 positions).

use nova_errors::Diagnostic;

/// Maximum token positions for architecture ID 3 / NOVA-1.
pub(crate) const MAX_CONTEXT_TOKENS: u64 = 32_768;
/// Stable registered error used for a request whose declared bound exceeds the
/// published maximum. This does not introduce a new error-code family.
pub(crate) const CONTEXT_LIMIT_ERROR_CODE: &str = "NOVA5014";

/// Return the effective runtime context limit for an architecture.
pub(crate) fn context_limit_for_architecture(architecture_id: u32) -> u64 {
    match architecture_id {
        2 => 64,
        3 => MAX_CONTEXT_TOKENS,
        _ => MAX_CONTEXT_TOKENS,
    }
}

/// Build a structured context-overflow diagnostic without changing session data.
fn context_limit_error(limit: u64, prompt_tokens: u64, requested_new_tokens: u32) -> Diagnostic {
    let requested = u64::from(requested_new_tokens);
    let total = prompt_tokens.saturating_add(requested);
    let remaining = limit.saturating_sub(prompt_tokens);
    Diagnostic::new(
        CONTEXT_LIMIT_ERROR_CODE,
        format!(
            "context limit exceeded (requested: {total}, maximum: {limit}); prompt/session tokens: {prompt_tokens}; requested new tokens: {requested}; remaining context: {remaining}. Conversation was preserved."
        ),
    )
}

/// Validate the exact token accounting used by generation. No KV allocation or
/// silent reduction is performed by this check.
pub(crate) fn validate_context_request(
    limit: u64,
    prompt_tokens: u64,
    requested_new_tokens: u32,
) -> Result<(), Diagnostic> {
    let total = prompt_tokens
        .checked_add(u64::from(requested_new_tokens))
        .ok_or_else(|| Diagnostic::new("NOVA8006", "context token count overflow"))?;
    if total > limit {
        return Err(context_limit_error(limit, prompt_tokens, requested_new_tokens));
    }
    Ok(())
}

/// Defensive guard used immediately before processing a position. Valid
/// positions are `0 .. limit-1`; an index equal to the limit is rejected.
pub(crate) fn validate_position_index(limit: u64, position: usize) -> Result<(), Diagnostic> {
    let position = u64::try_from(position)
        .map_err(|_| Diagnostic::new("NOVA8006", "position index does not fit u64"))?;
    if position >= limit {
        return Err(context_limit_error(limit, position, 0));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_boundary_accepts_exact_limit() {
        assert!(validate_context_request(MAX_CONTEXT_TOKENS, 32_000, 768).is_ok());
        assert!(validate_context_request(MAX_CONTEXT_TOKENS, 32_767, 1).is_ok());
        assert!(validate_context_request(MAX_CONTEXT_TOKENS, 32_768, 0).is_ok());
    }

    #[test]
    fn context_boundary_rejects_limit_plus_one() {
        for (prompt, requested) in [(32_000, 769), (32_768, 1), (32_769, 0), (32_767, 2)] {
            let error = validate_context_request(MAX_CONTEXT_TOKENS, prompt, requested)
                .expect_err("limit+1 must be refused");
            assert_eq!(error.code, CONTEXT_LIMIT_ERROR_CODE);
            assert!(error.message.contains(&format!("maximum: {MAX_CONTEXT_TOKENS}")));
            assert!(error.message.contains(&format!("requested new tokens: {requested}")));
            assert!(error.message.contains("Conversation was preserved"));
        }
    }

    #[test]
    fn error_preserves_accounting_without_silent_reduction() {
        let error = validate_context_request(MAX_CONTEXT_TOKENS, 32_000, 769)
            .expect_err("overflow must be refused");
        assert!(error.message.contains("requested: 32769"));
        assert!(error.message.contains("prompt/session tokens: 32000"));
        assert!(error.message.contains("requested new tokens: 769"));
        assert!(error.message.contains("remaining context: 768"));
    }

    #[test]
    fn limit_minus_one_is_accepted() {
        assert!(validate_context_request(MAX_CONTEXT_TOKENS, 32_000, 767).is_ok());
        assert!(validate_context_request(MAX_CONTEXT_TOKENS, 32_766, 1).is_ok());
        assert!(validate_context_request(MAX_CONTEXT_TOKENS, 32_768, 0).is_ok());
    }

    #[test]
    fn u64_max_addition_is_rejected_without_wraparound() {
        let error = validate_context_request(MAX_CONTEXT_TOKENS, u64::MAX, 1)
            .expect_err("checked addition must reject overflow");
        assert_eq!(error.code, "NOVA8006");
        assert!(error.message.contains("context token count overflow"));

        let error = validate_context_request(MAX_CONTEXT_TOKENS, 1, u32::MAX)
            .expect_err("the largest value accepted by the runtime request type must be refused");
        assert_eq!(error.code, CONTEXT_LIMIT_ERROR_CODE);
        assert!(error.message.contains("requested: 4294967296"));
        assert!(error.message.contains("requested new tokens: 4294967295"));
    }

    #[test]
    fn position_guard_is_off_by_one_safe() {
        assert!(validate_position_index(MAX_CONTEXT_TOKENS, 32_767).is_ok());
        let error = validate_position_index(MAX_CONTEXT_TOKENS, 32_768)
            .expect_err("index equal to the limit must be refused");
        assert_eq!(error.code, CONTEXT_LIMIT_ERROR_CODE);
    }

    #[test]
    fn smaller_architecture_limit_is_respected() {
        assert_eq!(context_limit_for_architecture(2), 64);
        assert_eq!(context_limit_for_architecture(3), MAX_CONTEXT_TOKENS);
        assert!(validate_context_request(context_limit_for_architecture(2), 64, 0).is_ok());
        assert!(validate_context_request(context_limit_for_architecture(2), 64, 1).is_err());
    }
}
