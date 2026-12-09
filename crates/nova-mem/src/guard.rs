//! RAII budget reservation guard.
//!
//! Phase B, unit B-2. Wraps a [`ResidencyLedger`](crate::ResidencyLedger)
//! reservation so that the reserved bytes are released automatically if the
//! owning operation fails, unless explicitly committed.
//!
//! # Use
//!
//! ```ignore
//! let tensor_id = ledger.register(&path, ResidencyTier::Cold, size)?;
//! let guard = BudgetReservationGuard::new(&mut ledger, path, tensor_id);
//! // ... stream payload into storage ...
//! guard.commit(); // keep the reservation on success
//! // on any early return, Drop releases the reservation instead
//! ```

use crate::ResidencyLedger;
use nova_budget::BudgetPath;

/// Guards a budget reservation taken on a [`ResidencyLedger`].
///
/// On drop, if [`commit`](Self::commit) has not been called, the reservation
/// is released back to the ledger and the tensor entry is removed. This
/// guarantees that a failed tensor load never leaks budget reservations.
pub struct BudgetReservationGuard<'a> {
    ledger: &'a mut ResidencyLedger,
    #[allow(dead_code)]
    path: BudgetPath,
    tensor_id: u64,
    committed: bool,
}

impl<'a> BudgetReservationGuard<'a> {
    /// Create a guard for `tensor_id` on `ledger`. The reservation is owned by
    /// `ledger`; the guard only arranges its release on failure.
    pub fn new(
        ledger: &'a mut ResidencyLedger,
        path: BudgetPath,
        tensor_id: u64,
    ) -> Self {
        let _ = path; // retained for API symmetry; used by callers for diagnostics
        Self {
            ledger,
            path,
            tensor_id,
            committed: false,
        }
    }

    /// Mark the reservation as committed. On drop, no release is performed;
    /// the reserved bytes remain charged to the ledger.
    pub fn commit(mut self) {
        self.committed = true;
        // `forget` would prevent Drop entirely, but we simply set the flag and
        // let Drop run (it checks the flag). `std::mem::forget` is avoided so
        // the flag is still observable in tests if needed.
    }
}

impl<'a> Drop for BudgetReservationGuard<'a> {
    fn drop(&mut self) {
        if !self.committed {
            let _ = self.ledger.release(self.tensor_id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ResidencyLedger, ResidencyPolicy, ResidencyTier};
    use nova_budget::{BudgetLevel, ResourceEnvelope};

    fn envelope() -> ResourceEnvelope {
        ResourceEnvelope::new()
            .with_limit(BudgetLevel::Session, 1 << 30)
            .with_limit(BudgetLevel::Model, 1 << 30)
            .with_limit(BudgetLevel::Operation, 1 << 30)
    }

    fn path() -> BudgetPath {
        BudgetPath::new().push(BudgetLevel::Session)
    }

    #[test]
    fn committed_guard_keeps_reservation() {
        let mut ledger = ResidencyLedger::new(&envelope(), ResidencyPolicy::default());
        let path = path();
        let id = ledger.register(&path, ResidencyTier::Hot, 100_000).unwrap();
        let guard = BudgetReservationGuard::new(&mut ledger, path, id);
        guard.commit();
        // After commit, release does nothing on drop (guard is consumed).
        assert_eq!(ledger.resident_bytes(id), 100_000);
        // Tensor remains tracked.
        assert_eq!(ledger.total_resident_bytes(), 100_000);
    }

    #[test]
    fn uncommitted_guard_releases_on_drop() {
        let mut ledger = ResidencyLedger::new(&envelope(), ResidencyPolicy::default());
        let path = path();
        let id = ledger.register(&path, ResidencyTier::Hot, 100_000).unwrap();
        {
            let _guard = BudgetReservationGuard::new(&mut ledger, path, id);
            // Guard dropped here releases the reservation.
        }
        assert_eq!(ledger.total_resident_bytes(), 0);
    }

    #[test]
    fn guard_on_cold_tensor_is_noop() {
        let mut ledger = ResidencyLedger::new(&envelope(), ResidencyPolicy::default());
        let path = path();
        let id = ledger.register(&path, ResidencyTier::Cold, 100_000).unwrap();
        {
            let _guard = BudgetReservationGuard::new(&mut ledger, path, id);
        }
        assert_eq!(ledger.resident_bytes(id), 0);
    }
}
