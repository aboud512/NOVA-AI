//! The aligned path (`MEMORY_ENGINE_SPEC.md` §3.3).
//!
//! Allocations that require a specific alignment are served from a
//! dedicated path with a **64-byte guarantee** — the alignment the
//! vectorised execution tiers and the tensor descriptors use. An
//! over-alignment request is rounded up to the next supported boundary
//! and **the rounding is charged to the budget**.

#![forbid(unsafe_code)]

use nova_budget::{BudgetPath, Ledger, ReservationId};

/// The alignment the path guarantees.
pub const GUARANTEED_ALIGNMENT: u64 = 64;

/// One aligned allocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AlignedAllocation {
    /// The allocation's bytes — already rounded up.
    pub bytes: Vec<u8>,
    /// The alignment the allocation satisfies.
    pub alignment: u64,
    /// The reservation that paid for it.
    pub reservation: ReservationId,
}

/// The aligned path.
#[derive(Debug, Default)]
pub struct Aligned {
    outstanding: Vec<AlignedAllocation>,
}

impl Aligned {
    /// An empty path.
    pub fn new() -> Aligned {
        Aligned::default()
    }

    /// The number of outstanding allocations.
    pub fn outstanding(&self) -> usize {
        self.outstanding.len()
    }

    /// The allocations handed out and not yet released.
    pub fn outstanding_allocations(&self) -> &[AlignedAllocation] {
        &self.outstanding
    }

    /// Allocates `bytes` with at least `alignment`.
    ///
    /// The reservation covers the **rounded** size, so the rounding is
    /// charged to the path.
    pub fn alloc(
        &mut self,
        ledger: &mut Ledger,
        bytes: u64,
        alignment: u64,
        path: &BudgetPath,
    ) -> Result<AlignedAllocation, nova_budget::OutOfBudgetError> {
        let alignment = alignment.max(GUARANTEED_ALIGNMENT);
        let rounded = crate::arena::round_up(bytes, alignment);
        let reservation = ledger.try_reserve(path, rounded)?;
        let allocation = AlignedAllocation {
            bytes: vec![0u8; rounded as usize],
            alignment,
            reservation,
        };
        self.outstanding.push(allocation.clone());
        Ok(allocation)
    }

    /// Releases an allocation and returns the bytes to the budget.
    pub fn release(&mut self, ledger: &mut Ledger, allocation: AlignedAllocation) -> u64 {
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
