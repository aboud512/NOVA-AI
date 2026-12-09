//! The allocator facade — the bytes half of the memory budget.
//!
//! `nova-budget` implements the **accounting** half of
//! `MEMORY_ENGINE_SPEC.md` §4: the hierarchy, the pre-flight
//! reservation discipline and the structured refusal. This module is the
//! other half: the **bytes**. Every family — arena, pool, aligned,
//! scratch, fallback — **reserves from the one accountant before it
//! hands out a single byte**, and every refusal is the accountant's own
//! `OutOfBudgetError`, carried unchanged: its code is chosen by the
//! level that refused (`NOVA4001` for a session/model/layer ceiling,
//! `NOVA4021` for an operation charge), and it names the requested
//! bytes, the available bytes, the reserved bytes and the path.
//!
//! # The discipline
//!
//! 1. The request's byte count is a function of the request, not of the
//!    machine's free memory.
//! 2. The reservation is taken **before** any byte is handed out.
//! 3. A refusal leaves the allocator **untouched**: nothing is
//!    allocated, nothing is counted.
//! 4. The release is reconciled against actual consumption; the
//!    difference returns to the parent node.
//!
//! # One accountant
//!
//! Every family charges the same `Ledger` and reports to the same
//! counters. There is no second accounting path, and no family may hand
//! out a byte that the ledger has not reserved.

#![forbid(unsafe_code)]

use nova_budget::{BudgetLevel, BudgetPath, Ledger, OutOfBudgetError, ReservationId, ResourceEnvelope};
use nova_errors::Diagnostic;

use crate::aligned::Aligned;
use crate::arena::Arena;
use crate::fallback::Fallback;
use crate::metrics::Metrics;
use crate::pool::Pool;
use crate::scratch::Scratch;

/// The registered code of an allocation that exceeded its grant
/// (`NOVA4003` `allocation_failed` — an allocation failed at runtime
/// despite a reservation).
pub const ALLOCATION_FAILED: &str = "NOVA4003";

/// Which allocator family serves a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AllocatorKind {
    /// The bump arena (`MEMORY_ENGINE_SPEC.md` §3.1).
    Arena,
    /// The slab/pool (§3.2).
    Pool,
    /// The aligned path (§3.3).
    Aligned,
    /// The per-region scratch allocator (§3.6).
    Scratch,
    /// The metered general path (§3.7).
    Fallback,
}

impl AllocatorKind {
    /// Every kind, in the taxonomy's order.
    pub const ALL: [AllocatorKind; 5] = [
        AllocatorKind::Arena,
        AllocatorKind::Pool,
        AllocatorKind::Aligned,
        AllocatorKind::Scratch,
        AllocatorKind::Fallback,
    ];

    /// The kind's name, as the taxonomy names it.
    pub const fn as_str(self) -> &'static str {
        match self {
            AllocatorKind::Arena => "arena",
            AllocatorKind::Pool => "pool",
            AllocatorKind::Aligned => "aligned",
            AllocatorKind::Scratch => "scratch",
            AllocatorKind::Fallback => "fallback",
        }
    }
}

/// What a family holds for an outstanding allocation.
///
/// The families keep their **own** records — the arena's allocation, the
/// pool's buffer, the aligned allocation, the fallback allocation — and
/// the facade holds only the identifier. The family's record is the
/// single source of truth, so the bytes a holder wrote are the bytes the
/// next holder of a recycled buffer receives.
#[derive(Debug, Clone, PartialEq, Eq)]
enum FamilyAllocation {
    /// A bump-arena allocation.
    Arena(ReservationId),
    /// A pooled buffer.
    Pool(ReservationId),
    /// An aligned allocation.
    Aligned(ReservationId),
    /// A scratch block, filed under its key.
    Scratch(String),
    /// A fallback allocation.
    Fallback(ReservationId),
}

/// An outstanding reservation, as the facade records it.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Outstanding {
    id: ReservationId,
    granted: u64,
    consumed: u64,
    kind: AllocatorKind,
    path: BudgetPath,
    payload: FamilyAllocation,
}

/// A granted reservation and the bytes it pays for.
///
/// The handle is the *authority* for the allocation: a request that
/// needs more than the grant is refused (`NOVA4003`) rather than served.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReservationHandle {
    id: ReservationId,
    granted: u64,
    consumed: u64,
    kind: AllocatorKind,
    path: BudgetPath,
}

impl ReservationHandle {
    /// The reservation's identifier.
    pub fn id(&self) -> ReservationId {
        self.id
    }

    /// The bytes the reservation granted.
    pub fn granted_bytes(&self) -> u64 {
        self.granted
    }

    /// The bytes the holder consumed of the grant.
    pub fn consumed_bytes(&self) -> u64 {
        self.consumed
    }

    /// The family that served the request.
    pub fn kind(&self) -> AllocatorKind {
        self.kind
    }

    /// The path the reservation was charged against.
    pub fn path(&self) -> &BudgetPath {
        &self.path
    }

    /// The bytes of the grant that are still unused.
    pub fn remaining_bytes(&self) -> u64 {
        self.granted.saturating_sub(self.consumed)
    }
}

/// The runtime's allocator: one accountant, five families.
#[derive(Debug)]
pub struct Allocator {
    ledger: Ledger,
    arena: Arena,
    pool: Pool,
    aligned: Aligned,
    scratch: Scratch,
    fallback: Fallback,
    metrics: Metrics,
    outstanding: Vec<Outstanding>,
}

impl Allocator {
    /// An allocator over the given budget envelope.
    pub fn new(envelope: &ResourceEnvelope) -> Allocator {
        Allocator {
            ledger: Ledger::with_envelope(envelope),
            arena: Arena::new(),
            pool: Pool::new(),
            aligned: Aligned::new(),
            scratch: Scratch::new(),
            fallback: Fallback::new(),
            metrics: Metrics::new(),
            outstanding: Vec::new(),
        }
    }

    /// The accountant.
    pub fn ledger(&self) -> &Ledger {
        &self.ledger
    }

    /// The accountant, mutably.
    ///
    /// The **one** accountant is shared: the allocator charges it for
    /// the bytes it hands out, and the graph runner (`P4-W2`) charges
    /// it for the reservations it takes before an operation runs. There
    /// is no second accounting path — only one ledger, with one set of
    /// ceilings and one refusal rule.
    pub fn ledger_mut(&mut self) -> &mut Ledger {
        &mut self.ledger
    }

    /// The counters.
    pub fn metrics(&self) -> &Metrics {
        &self.metrics
    }

    /// The pool, for inspection and for the buffers it holds.
    pub fn pool(&self) -> &Pool {
        &self.pool
    }

    /// The pool, mutably.
    pub fn pool_mut(&mut self) -> &mut Pool {
        &mut self.pool
    }

    /// The number of reservations the accountant still holds.
    pub fn outstanding_reservations(&self) -> usize {
        self.ledger.outstanding_reservations()
    }

    /// Allocates `bytes`, served by `kind`, charged against `path`.
    ///
    /// The reservation is taken **first**. A refusal is the accountant's
    /// own error, carried unchanged, and leaves the allocator untouched —
    /// no bytes handed out, no counter moved.
    ///
    /// The pool serves only its fixed size classes; a request no class
    /// fits is routed to the metered fallback path, and the handle says
    /// so.
    pub fn alloc(
        &mut self,
        kind: AllocatorKind,
        bytes: u64,
        alignment: u64,
        path: &BudgetPath,
    ) -> Result<ReservationHandle, OutOfBudgetError> {
        let (id, granted, payload, served) = match kind {
            AllocatorKind::Arena => {
                let allocation = self.arena.alloc(&mut self.ledger, bytes, alignment, path)?;
                let granted = allocation.len as u64;
                (
                    allocation.reservation,
                    granted,
                    FamilyAllocation::Arena(allocation.reservation),
                    kind,
                )
            }
            AllocatorKind::Pool => match self.pool.alloc(&mut self.ledger, bytes, path)? {
                Some(buffer) => {
                    let granted = buffer.class;
                    (
                        buffer.reservation,
                        granted,
                        FamilyAllocation::Pool(buffer.reservation),
                        kind,
                    )
                }
                None => {
                    // No class serves the request: the metered fallback
                    // path serves it instead (§3.7).
                    let allocation = self.fallback.alloc(&mut self.ledger, bytes, path)?;
                    (
                        allocation.reservation,
                        bytes,
                        FamilyAllocation::Fallback(allocation.reservation),
                        AllocatorKind::Fallback,
                    )
                }
            },
            AllocatorKind::Aligned => {
                let allocation = self.aligned.alloc(&mut self.ledger, bytes, alignment, path)?;
                let granted = allocation.bytes.len() as u64;
                (
                    allocation.reservation,
                    granted,
                    FamilyAllocation::Aligned(allocation.reservation),
                    kind,
                )
            }
            AllocatorKind::Scratch => {
                let key = self.scratch.reserve(&mut self.ledger, bytes, path)?;
                let reservation = self
                    .scratch
                    .block(&key)
                    .expect("the block was just reserved")
                    .reservation;
                (
                    reservation,
                    bytes,
                    FamilyAllocation::Scratch(key),
                    kind,
                )
            }
            AllocatorKind::Fallback => {
                let allocation = self.fallback.alloc(&mut self.ledger, bytes, path)?;
                (
                    allocation.reservation,
                    bytes,
                    FamilyAllocation::Fallback(allocation.reservation),
                    kind,
                )
            }
        };

        self.outstanding.push(Outstanding {
            id,
            granted,
            consumed: 0,
            kind: served,
            path: path.clone(),
            payload,
        });
        self.metrics.record_allocation(served, granted);
        Ok(ReservationHandle {
            id,
            granted,
            consumed: 0,
            kind: served,
            path: path.clone(),
        })
    }

    /// Charges `bytes` against an existing grant.
    ///
    /// A grant is **authoritative**: a request that would exceed it is
    /// refused with `NOVA4003` — the allocation failed at runtime
    /// despite the reservation. The ledger is not touched by the
    /// refusal.
    pub fn charge(
        &mut self,
        handle: &mut ReservationHandle,
        bytes: u64,
    ) -> Result<(), Diagnostic> {
        let requested = handle.consumed.saturating_add(bytes);
        if requested > handle.granted {
            return Err(Diagnostic::new(
                ALLOCATION_FAILED,
                format!(
                    "the allocation needs {requested} bytes but the reservation granted {}",
                    handle.granted
                ),
            )
            .with_path("memory.allocator".to_owned())
            .with_hint("Reserve the bytes before using them.".to_owned()));
        }
        handle.consumed = requested;
        if let Some(outstanding) = self
            .outstanding
            .iter_mut()
            .find(|outstanding| outstanding.id == handle.id)
        {
            outstanding.consumed = requested;
        }
        Ok(())
    }

    /// Releases a reservation, reconciling it against the consumption.
    ///
    /// The reservation returns to the budget — the consumed bytes and the
    /// difference alike (§4.2.4) — the family's buffer goes back to its
    /// family (a pooled buffer is recycled, not zeroed), and the counters
    /// follow.
    pub fn release(&mut self, handle: &mut ReservationHandle) -> u64 {
        let Some(position) = self
            .outstanding
            .iter()
            .position(|outstanding| outstanding.id == handle.id)
        else {
            return 0;
        };
        let outstanding = self.outstanding.remove(position);
        let released = match outstanding.payload {
            FamilyAllocation::Arena(reservation) => {
                self.arena.release_by_id(&mut self.ledger, reservation)
            }
            FamilyAllocation::Pool(reservation) => {
                self.pool.release_by_id(&mut self.ledger, reservation)
            }
            FamilyAllocation::Aligned(reservation) => {
                self.aligned.release_by_id(&mut self.ledger, reservation)
            }
            FamilyAllocation::Scratch(key) => self.scratch.release(&mut self.ledger, &key),
            FamilyAllocation::Fallback(reservation) => {
                self.fallback.release_by_id(&mut self.ledger, reservation)
            }
        };
        self.metrics.record_release(released);
        released
    }

    /// Releases every reservation the accountant still holds.
    ///
    /// The teardown path of the runtime uses it; it exists here so that a
    /// leak is always detectable and always recoverable.
    pub fn release_all(&mut self) -> u64 {
        let mut released = 0;
        for outstanding in std::mem::take(&mut self.outstanding) {
            released += match outstanding.payload {
                FamilyAllocation::Arena(reservation) => {
                    self.arena.release_by_id(&mut self.ledger, reservation)
                }
                FamilyAllocation::Pool(reservation) => {
                    self.pool.release_by_id(&mut self.ledger, reservation)
                }
                FamilyAllocation::Aligned(reservation) => {
                    self.aligned.release_by_id(&mut self.ledger, reservation)
                }
                FamilyAllocation::Scratch(key) => self.scratch.release(&mut self.ledger, &key),
                FamilyAllocation::Fallback(reservation) => {
                    self.fallback.release_by_id(&mut self.ledger, reservation)
                }
            };
        }
        released += self.arena.reset(&mut self.ledger);
        self.metrics.record_release(released);
        released
    }
}

/// The budget path a session-level charge uses.
pub fn session_path() -> BudgetPath {
    BudgetPath::of([BudgetLevel::Process, BudgetLevel::Session])
}

/// The budget path an operation-level charge uses.
pub fn operation_path() -> BudgetPath {
    BudgetPath::of([
        BudgetLevel::Process,
        BudgetLevel::Session,
        BudgetLevel::Operation,
    ])
}
