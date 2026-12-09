//! C-1 — Accuracy Budget for NOVA-DART.
//!
//! Defines the error and memory budgets for adaptive residual tile
//! selection, and tracks whether the budget was met.

/// The result of an accuracy-budget check.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetStatus {
    /// The accuracy budget was met (estimated error <= allowed error).
    Met,
    /// The accuracy budget was not met (estimated error > allowed error
    /// even after selecting all affordable tiles).
    Unmet,
}

/// The accuracy budget: maximum allowed error and maximum residual bytes.
#[derive(Debug, Clone)]
pub struct AccuracyBudget {
    /// Maximum allowed total absolute error (summed across outputs, or
    /// max per-output depending on interpretation).
    pub max_abs_error: f32,
    /// Maximum allowed per-output absolute error.
    pub max_per_output_error: Option<f32>,
    /// Maximum residual bytes that may be loaded.
    pub max_residual_bytes: usize,
}

impl AccuracyBudget {
    pub fn new(max_abs_error: f32, max_residual_bytes: usize) -> Self {
        Self {
            max_abs_error,
            max_per_output_error: None,
            max_residual_bytes,
        }
    }

    pub fn with_per_output(mut self, max_per_output_error: f32) -> Self {
        self.max_per_output_error = Some(max_per_output_error);
        self
    }

    /// Check whether an estimated error vector meets the budget.
    pub fn check(&self, estimated_errors: &[f32]) -> BudgetStatus {
        let total: f32 = estimated_errors.iter().sum();
        if total > self.max_abs_error {
            return BudgetStatus::Unmet;
        }
        if let Some(per_output) = self.max_per_output_error {
            if estimated_errors.iter().any(|&e| e > per_output) {
                return BudgetStatus::Unmet;
            }
        }
        BudgetStatus::Met
    }

    /// Check whether the total residual bytes fit the memory budget.
    pub fn check_memory(&self, residual_bytes: usize) -> bool {
        residual_bytes <= self.max_residual_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_met_when_error_below_limit() {
        let budget = AccuracyBudget::new(10.0, 1000);
        let errors = vec![2.0, 3.0, 4.0]; // total 9.0 <= 10.0
        assert_eq!(budget.check(&errors), BudgetStatus::Met);
    }

    #[test]
    fn budget_unmet_when_error_exceeds_limit() {
        let budget = AccuracyBudget::new(10.0, 1000);
        let errors = vec![6.0, 6.0]; // total 12.0 > 10.0
        assert_eq!(budget.check(&errors), BudgetStatus::Unmet);
    }

    #[test]
    fn per_output_limit_enforced() {
        let budget = AccuracyBudget::new(100.0, 1000).with_per_output(5.0);
        let errors = vec![2.0, 6.0, 2.0]; // total 10.0 <= 100, but 6.0 > 5.0 per-output
        assert_eq!(budget.check(&errors), BudgetStatus::Unmet);
    }

    #[test]
    fn memory_budget_check() {
        let budget = AccuracyBudget::new(10.0, 100);
        assert!(budget.check_memory(50));
        assert!(!budget.check_memory(200));
    }
}
