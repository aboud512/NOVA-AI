//! C-2 — Memory Budget Tracker for NOVA-DART.
//!
//! Tracks memory usage across base weights, residual cache, metadata, and
//! temporary buffers. Integrates with [`ResidencyLedger`](crate::nova_mem::ResidencyLedger)
//! and [`nova-budget::Ledger`] for pre-flight reservation.

use crate::error::DartError;
use nova_budget::{BudgetLevel, BudgetPath, ResourceEnvelope};
use nova_mem::ResidencyLedger;

/// Comprehensive memory accounting for a DART computation.
#[derive(Debug, Clone, Default)]
pub struct DartMemoryAccounting {
    /// Base INT8 weight bytes resident.
    pub base_resident_bytes: u64,
    /// Residual cache bytes currently resident.
    pub residual_cache_bytes: u64,
    /// Tile metadata bytes.
    pub metadata_bytes: u64,
    /// Temporary buffer bytes (scratch, staging).
    pub temporary_bytes: u64,
    /// Total bytes reserved against the budget.
    pub reserved_bytes: u64,
    /// Total bytes released back to the budget.
    pub released_bytes: u64,
    /// Peak reserved bytes observed.
    pub peak_reserved_bytes: u64,
}

impl DartMemoryAccounting {
    /// Total logical memory tracked (all categories).
    pub fn total_tracked_bytes(&self) -> u64 {
        self.base_resident_bytes
            .saturating_add(self.residual_cache_bytes)
            .saturating_add(self.metadata_bytes)
            .saturating_add(self.temporary_bytes)
    }

    /// Net currently reserved (reserved minus released).
    pub fn net_reserved_bytes(&self) -> u64 {
        self.reserved_bytes.saturating_sub(self.released_bytes)
    }
}

/// Tracks memory budgets for DART operations.
///
/// Integrates with [`ResidencyLedger`] to reserve bytes before use and
/// release them after. All accounting is logical — no RSS measurement.
pub struct DartBudgetTracker {
    ledger: ResidencyLedger,
    budget_path: BudgetPath,
    accounting: DartMemoryAccounting,
}

impl DartBudgetTracker {
    /// Create a new tracker with the given budget envelope.
    pub fn new(envelope: &ResourceEnvelope) -> Self {
        let ledger = ResidencyLedger::new(envelope, Default::default());
        Self {
            ledger,
            budget_path: BudgetPath::new()
                .push(BudgetLevel::Session)
                .push(BudgetLevel::Model)
                .push(BudgetLevel::Operation),
            accounting: DartMemoryAccounting::default(),
        }
    }

    /// Reserve base weight bytes against the budget.
    pub fn reserve_base(&mut self, bytes: u64) -> Result<(), DartError> {
        self.ledger
            .try_reserve_bytes(&self.budget_path, bytes)
            .map_err(|_| DartError::MemoryBudgetExceeded)?;
        self.accounting.base_resident_bytes =
            self.accounting.base_resident_bytes.saturating_add(bytes);
        self.accounting.reserved_bytes =
            self.accounting.reserved_bytes.saturating_add(bytes);
        self.accounting.peak_reserved_bytes = self
            .accounting
            .peak_reserved_bytes
            .max(self.accounting.reserved_bytes);
        Ok(())
    }

    /// Reserve residual cache bytes against the budget.
    pub fn reserve_residual(&mut self, bytes: u64) -> Result<(), DartError> {
        self.ledger
            .try_reserve_bytes(&self.budget_path, bytes)
            .map_err(|_| DartError::MemoryBudgetExceeded)?;
        self.accounting.residual_cache_bytes =
            self.accounting.residual_cache_bytes.saturating_add(bytes);
        self.accounting.reserved_bytes =
            self.accounting.reserved_bytes.saturating_add(bytes);
        self.accounting.peak_reserved_bytes = self
            .accounting
            .peak_reserved_bytes
            .max(self.accounting.reserved_bytes);
        Ok(())
    }

    /// Reserve metadata bytes against the budget.
    pub fn reserve_metadata(&mut self, bytes: u64) -> Result<(), DartError> {
        self.ledger
            .try_reserve_bytes(&self.budget_path, bytes)
            .map_err(|_| DartError::MemoryBudgetExceeded)?;
        self.accounting.metadata_bytes =
            self.accounting.metadata_bytes.saturating_add(bytes);
        self.accounting.reserved_bytes =
            self.accounting.reserved_bytes.saturating_add(bytes);
        self.accounting.peak_reserved_bytes = self
            .accounting
            .peak_reserved_bytes
            .max(self.accounting.reserved_bytes);
        Ok(())
    }

    /// Reserve temporary buffer bytes against the budget.
    pub fn reserve_temporary(&mut self, bytes: u64) -> Result<(), DartError> {
        self.ledger
            .try_reserve_bytes(&self.budget_path, bytes)
            .map_err(|_| DartError::MemoryBudgetExceeded)?;
        self.accounting.temporary_bytes =
            self.accounting.temporary_bytes.saturating_add(bytes);
        self.accounting.reserved_bytes =
            self.accounting.reserved_bytes.saturating_add(bytes);
        self.accounting.peak_reserved_bytes = self
            .accounting
            .peak_reserved_bytes
            .max(self.accounting.reserved_bytes);
        Ok(())
    }

    /// Release previously reserved bytes.
    pub fn release(&mut self, bytes: u64) -> Result<(), DartError> {
        // Release from the most recent reservation category first.
        // For simplicity, we just track the total released.
        self.accounting.released_bytes =
            self.accounting.released_bytes.saturating_add(bytes);
        self.accounting.reserved_bytes =
            self.accounting.reserved_bytes.saturating_sub(bytes);
        Ok(())
    }

    /// Release base weight bytes.
    pub fn release_base(&mut self, bytes: u64) -> Result<(), DartError> {
        self.accounting.base_resident_bytes =
            self.accounting.base_resident_bytes.saturating_sub(bytes);
        self.release(bytes)
    }

    /// Release residual cache bytes.
    pub fn release_residual(&mut self, bytes: u64) -> Result<(), DartError> {
        self.accounting.residual_cache_bytes =
            self.accounting.residual_cache_bytes.saturating_sub(bytes);
        self.release(bytes)
    }

    /// Release temporary buffer bytes.
    pub fn release_temporary(&mut self, bytes: u64) -> Result<(), DartError> {
        self.accounting.temporary_bytes =
            self.accounting.temporary_bytes.saturating_sub(bytes);
        self.release(bytes)
    }

    /// Current memory accounting snapshot.
    pub fn accounting(&self) -> &DartMemoryAccounting {
        &self.accounting
    }

    /// Check if a proposed reservation would fit within remaining budget.
    pub fn can_reserve(&mut self, bytes: u64) -> bool {
        self.ledger
            .try_reserve_bytes(&self.budget_path, bytes)
            .is_ok()
    }

    /// Total resident bytes (base + residual + metadata + temporary).
    pub fn total_resident_bytes(&self) -> u64 {
        self.accounting.total_tracked_bytes()
    }

    /// Snapshot of the underlying budget ledger.
    pub fn ledger_snapshot(&self) -> nova_budget::LedgerSnapshot {
        self.ledger.snapshot()
    }
}

impl Default for DartBudgetTracker {
    fn default() -> Self {
        Self::new(&ResourceEnvelope::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nova_budget::ResourceEnvelope;

    #[test]
    fn reserve_and_release_base() {
        let envelope = ResourceEnvelope::new()
            .with_limit(nova_budget::BudgetLevel::Session, 1 << 30);
        let mut tracker = DartBudgetTracker::new(&envelope);

        tracker.reserve_base(1000).unwrap();
        assert_eq!(tracker.accounting().base_resident_bytes, 1000);
        assert_eq!(tracker.accounting().reserved_bytes, 1000);

        tracker.release_base(500).unwrap();
        assert_eq!(tracker.accounting().base_resident_bytes, 500);
        assert_eq!(tracker.accounting().reserved_bytes, 500);
    }

    #[test]
    fn reserve_residual_and_metadata() {
        let envelope = ResourceEnvelope::new()
            .with_limit(nova_budget::BudgetLevel::Session, 1 << 30);
        let mut tracker = DartBudgetTracker::new(&envelope);

        tracker.reserve_residual(2000).unwrap();
        tracker.reserve_metadata(100).unwrap();

        assert_eq!(tracker.accounting().residual_cache_bytes, 2000);
        assert_eq!(tracker.accounting().metadata_bytes, 100);
        assert_eq!(tracker.accounting().total_tracked_bytes(), 2100);
        assert_eq!(tracker.accounting().reserved_bytes, 2100);
    }

    #[test]
    fn budget_exceeded_refused() {
        let envelope = ResourceEnvelope::new()
            .with_limit(nova_budget::BudgetLevel::Operation, 100);
        let mut tracker = DartBudgetTracker::new(&envelope);

        tracker.reserve_base(50).unwrap();
        assert!(tracker.reserve_base(60).is_err()); // would exceed 100
    }

    #[test]
    fn peak_tracking() {
        let envelope = ResourceEnvelope::new()
            .with_limit(nova_budget::BudgetLevel::Session, 1 << 30);
        let mut tracker = DartBudgetTracker::new(&envelope);

        tracker.reserve_base(1000).unwrap();
        tracker.release_base(500).unwrap();
        tracker.reserve_residual(300).unwrap();

        // Peak should be 1000 (highest point reached).
        assert_eq!(tracker.accounting().peak_reserved_bytes, 1000);
    }

    #[test]
    fn default_tracker_is_empty() {
        let tracker = DartBudgetTracker::default();
        assert_eq!(tracker.accounting().total_tracked_bytes(), 0);
        assert_eq!(tracker.accounting().reserved_bytes, 0);
    }
}
