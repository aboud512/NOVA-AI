//! The slab / pool (`MEMORY_ENGINE_SPEC.md` §3.2).
//!
//! Free lists per size class, serving the reusable fixed-size buffers that
//! dominate inference traffic. A buffer returned to the pool is
//! **recycled, not zeroed**; correctness rests on the producer rewriting
//! the region it publishes.
//!
//! The classes are fixed and bounded: a request larger than the largest
//! class is **not** served here — the facade routes it to the metered
//! fallback path (`MEMORY_ENGINE_SPEC.md` §3.7).

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use nova_budget::{BudgetPath, Ledger, ReservationId};

/// The pool's size classes, in bytes.
pub const SIZE_CLASSES: [u64; 8] = [16, 32, 64, 128, 256, 512, 1024, 4096];

/// One buffer the pool handed out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PoolBuffer {
    /// The buffer's contents — recycled, not zeroed.
    pub bytes: Vec<u8>,
    /// The reservation that paid for the buffer.
    pub reservation: ReservationId,
    /// The size class the buffer came from.
    pub class: u64,
}

/// A pool of reusable buffers.
#[derive(Debug, Default)]
pub struct Pool {
    free: BTreeMap<u64, Vec<Vec<u8>>>,
    outstanding: Vec<PoolBuffer>,
}

impl Pool {
    /// An empty pool.
    pub fn new() -> Pool {
        Pool::default()
    }

    /// The size class that serves `bytes`, if any.
    pub fn class_for(bytes: u64) -> Option<u64> {
        SIZE_CLASSES.iter().copied().find(|class| *class >= bytes)
    }

    /// The number of buffers the pool is holding for reuse.
    pub fn free_buffers(&self) -> usize {
        self.free.values().map(Vec::len).sum()
    }

    /// The number of buffers handed out and not yet returned.
    pub fn outstanding(&self) -> usize {
        self.outstanding.len()
    }

    /// The buffers handed out and not yet returned.
    pub fn outstanding_buffers(&self) -> &[PoolBuffer] {
        &self.outstanding
    }

    /// The buffers handed out and not yet returned, mutably.
    pub fn outstanding_buffers_mut(&mut self) -> &mut [PoolBuffer] {
        &mut self.outstanding
    }

    /// Allocates a buffer of at least `bytes`.
    ///
    /// `None` means **no size class serves the request** — the caller
    /// routes it to the fallback path. The reservation is taken before a
    /// buffer is handed out.
    pub fn alloc(
        &mut self,
        ledger: &mut Ledger,
        bytes: u64,
        path: &BudgetPath,
    ) -> Result<Option<PoolBuffer>, nova_budget::OutOfBudgetError> {
        let Some(class) = Pool::class_for(bytes) else {
            return Ok(None);
        };
        let reservation = ledger.try_reserve(path, class)?;
        // A recycled buffer is reused **as it is** — it is not zeroed.
        let buffer = match self.free.get_mut(&class).and_then(Vec::pop) {
            Some(mut recycled) => {
                recycled.truncate(class as usize);
                recycled
            }
            None => vec![0u8; class as usize],
        };
        let handle = PoolBuffer {
            bytes: buffer,
            reservation,
            class,
        };
        self.outstanding.push(handle.clone());
        Ok(Some(handle))
    }

    /// Returns a buffer to the pool and releases its reservation.
    ///
    /// The bytes go back to the free list **without being zeroed**.
    pub fn release(&mut self, ledger: &mut Ledger, buffer: PoolBuffer) -> u64 {
        self.release_by_id(ledger, buffer.reservation)
    }

    /// Returns the buffer a reservation paid for to the free list.
    ///
    /// The pool's own record is the source of truth: the bytes the holder
    /// wrote are the bytes the next holder receives.
    pub fn release_by_id(&mut self, ledger: &mut Ledger, reservation: ReservationId) -> u64 {
        let Some(position) = self
            .outstanding
            .iter()
            .position(|outstanding| outstanding.reservation == reservation)
        else {
            return 0;
        };
        let buffer = self.outstanding.remove(position);
        let released = ledger.release(reservation).unwrap_or(0);
        let class = buffer.class;
        let mut bytes = buffer.bytes;
        bytes.truncate(class as usize);
        self.free.entry(class).or_default().push(bytes);
        released
    }
}
