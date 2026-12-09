//! The bump arena (`MEMORY_ENGINE_SPEC.md` §3.1).
//!
//! One arena per scope. An allocation moves a forward pointer; the
//! release is a **bulk reset** that invalidates every buffer the arena
//! handed out. Long-lived data never comes from an arena — arenas hold
//! data whose lifetime is bounded by a region or module scope.
//!
//! Every allocation **reserves** from the hierarchical ledger *before* the
//! arena hands out bytes; the arena never allocates outside a reservation.

#![forbid(unsafe_code)]

use nova_budget::{BudgetPath, Ledger, ReservationId};

/// One allocation the arena made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaAllocation {
    /// The offset of the allocation inside the arena's buffer.
    pub offset: usize,
    /// The length of the allocation, in bytes.
    pub len: usize,
    /// The reservation that paid for it.
    pub reservation: ReservationId,
}

/// A bump arena over one contiguous buffer.
#[derive(Debug, Default)]
pub struct Arena {
    bytes: Vec<u8>,
    cursor: usize,
    allocations: Vec<ArenaAllocation>,
}

impl Arena {
    /// An empty arena.
    pub fn new() -> Arena {
        Arena::default()
    }

    /// The bytes the arena currently holds.
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Whether the arena holds nothing.
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// The number of live allocations.
    pub fn allocations(&self) -> usize {
        self.allocations.len()
    }

    /// The live allocations, in allocation order.
    pub fn live_allocations(&self) -> &[ArenaAllocation] {
        &self.allocations
    }

    /// Allocates `bytes`, aligned to `alignment`.
    ///
    /// The reservation is taken **first**; a refusal leaves the arena
    /// untouched.
    pub fn alloc(
        &mut self,
        ledger: &mut Ledger,
        bytes: u64,
        alignment: u64,
        path: &BudgetPath,
    ) -> Result<ArenaAllocation, nova_budget::OutOfBudgetError> {
        let alignment = alignment.max(1);
        let padded = round_up(bytes, alignment);
        let reservation = ledger.try_reserve(path, padded)?;
        let offset = round_up(self.cursor as u64, alignment) as usize;
        self.bytes.resize(offset + padded as usize, 0);
        self.cursor = offset + padded as usize;
        let allocation = ArenaAllocation {
            offset,
            len: padded as usize,
            reservation,
        };
        self.allocations.push(allocation);
        Ok(allocation)
    }

    /// Releases one allocation and returns its bytes to the budget.
    pub fn release_one(
        &mut self,
        ledger: &mut Ledger,
        allocation: ArenaAllocation,
    ) -> u64 {
        if let Some(position) = self
            .allocations
            .iter()
            .position(|live| live.reservation == allocation.reservation)
        {
            self.allocations.remove(position);
        }
        ledger.release(allocation.reservation).unwrap_or(0)
    }

    /// Releases the allocation a reservation paid for.
    pub fn release_by_id(&mut self, ledger: &mut Ledger, reservation: ReservationId) -> u64 {
        let Some(position) = self
            .allocations
            .iter()
            .position(|live| live.reservation == reservation)
        else {
            return 0;
        };
        let allocation = self.allocations.remove(position);
        ledger.release(allocation.reservation).unwrap_or(0)
    }

    /// Releases every allocation of the arena and returns the bytes to
    /// the budget — the arena's bulk reset.
    pub fn reset(&mut self, ledger: &mut Ledger) -> u64 {
        let mut released = 0;
        for allocation in std::mem::take(&mut self.allocations) {
            released += ledger.release(allocation.reservation).unwrap_or(0);
        }
        self.bytes.clear();
        self.cursor = 0;
        released
    }
}

/// Rounds `bytes` up to a multiple of `alignment`.
pub(crate) fn round_up(bytes: u64, alignment: u64) -> u64 {
    let alignment = alignment.max(1);
    let remainder = bytes % alignment;
    if remainder == 0 {
        bytes
    } else {
        bytes + (alignment - remainder)
    }
}
