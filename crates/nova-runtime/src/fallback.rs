//! The fallback path (`MEMORY_ENGINE_SPEC.md` §3.7).
//!
//! An allocation that no specialised path fits falls through to this
//! general path, which is **still metered**: it is charged to the budget
//! like every other family, counted in the metrics, and subject to the
//! same pre-flight reservation rules. The fallback exists to avoid a
//! failure on an unexpected shape — never to create an unaccounted path.

#![forbid(unsafe_code)]

use nova_budget::{BudgetPath, Ledger, ReservationId};

/// One fallback allocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FallbackAllocation {
    /// The allocation's bytes.
    pub bytes: Vec<u8>,
    /// The reservation that paid for it.
    pub reservation: ReservationId,
}

/// The metered general path.
#[derive(Debug, Default)]
pub struct Fallback {
    outstanding: Vec<FallbackAllocation>,
}

impl Fallback {
    /// An empty fallback path.
    pub fn new() -> Fallback {
        Fallback::default()
    }

    /// The number of outstanding allocations.
    pub fn outstanding(&self) -> usize {
        self.outstanding.len()
    }

    /// The allocations handed out and not yet released.
    pub fn outstanding_allocations(&self) -> &[FallbackAllocation] {
        &self.outstanding
    }

    /// Allocates exactly `bytes`.
    pub fn alloc(
        &mut self,
        ledger: &mut Ledger,
        bytes: u64,
        path: &BudgetPath,
    ) -> Result<FallbackAllocation, nova_budget::OutOfBudgetError> {
        let reservation = ledger.try_reserve(path, bytes)?;
        let allocation = FallbackAllocation {
            bytes: vec![0u8; bytes as usize],
            reservation,
        };
        self.outstanding.push(allocation.clone());
        Ok(allocation)
    }

    /// Releases an allocation and returns the bytes to the budget.
    pub fn release(&mut self, ledger: &mut Ledger, allocation: FallbackAllocation) -> u64 {
        self.release_by_id(ledger, allocation.reservation)
    }

    /// Releases the allocation a reservation paid for.
    pub fn release_by_id(&mut self, ledger: &mut Ledger, reservation: ReservationId) -> u64 {
        let Some(position) = self
            .outstanding
            .iter()
            .position(|outstanding| outstanding.reservation == reservation)
        else {
            return 0;
        };
        let allocation = self.outstanding.remove(position);
        ledger.release(allocation.reservation).unwrap_or(0)
    }
}
