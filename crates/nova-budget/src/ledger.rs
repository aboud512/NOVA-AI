//! The reservation ledger.
//!
//! The ledger holds the accounting state of a budget hierarchy: the bytes
//! reserved at each level, the peak, the number of reservations and releases,
//! and the outstanding reservations themselves.
//!
//! # The discipline
//!
//! * **Reserve before use.** A reservation is granted only if **every** level
//!   on the path can accommodate it (`MEMORY_ENGINE_SPEC.md` §4.1). There is
//!   no "try it and see": a refusal happens at reservation time, before any
//!   work starts.
//! * **Refuse, do not abort.** A refusal is a
//!   [`OutOfBudgetError`](crate::OutOfBudgetError) — a value. Nothing here
//!   panics, aborts or allocates.
//! * **Release returns the bytes.** A released reservation makes the capacity
//!   available again, so a long-lived session does not drift upwards.
//! * **Arithmetic never wraps.** Every addition is checked. An overflow is
//!   reported as a refusal, not as a wrapped-around total.
//!
//! # No bytes are touched
//!
//! The ledger counts. It does not allocate, does not call an allocator, does
//! not map memory and does not run anything. `reserved_bytes` is an
//! accounting figure, not a measurement of the process's resident set.

use std::collections::BTreeMap;

use crate::envelope::{BudgetLevel, BudgetPath, ResourceEnvelope};
use crate::out_of_budget::OutOfBudgetError;

/// The identifier of a granted reservation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ReservationId(u64);

impl ReservationId {
    /// The reservation's numeric identifier.
    pub const fn value(self) -> u64 {
        self.0
    }

    /// Builds a reservation identifier from its numeric value.
    ///
    /// Identifiers are issued by the ledger; this exists so a caller can name
    /// one it was given earlier.
    pub const fn from_value(value: u64) -> Self {
        ReservationId(value)
    }
}

impl std::fmt::Display for ReservationId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "r{}", self.0)
    }
}

/// The accounting state of one level of the hierarchy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct LevelState {
    limit: Option<u64>,
    reserved: u64,
    peak: u64,
}

/// A snapshot of the ledger's accounting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LedgerSnapshot {
    /// The bytes reserved at each level.
    pub reserved_by_level: BTreeMap<BudgetLevel, u64>,
    /// The peak bytes reserved at each level.
    pub peak_by_level: BTreeMap<BudgetLevel, u64>,
    /// The number of reservations granted and still outstanding.
    pub outstanding_reservations: usize,
    /// The total number of reservations granted.
    pub reservations_granted: u64,
    /// The total number of releases performed.
    pub releases_performed: u64,
    /// The total bytes released.
    pub bytes_released: u64,
}

/// Keeps the narrower of two failures.
///
/// The levels of a path run from the widest scope to the narrowest, so the
/// narrowest failing level is the most specific cause of the refusal. It is
/// the one whose ceiling the caller must raise, and it is the level the
/// refusal names.
fn narrower(current: Option<OutOfBudgetError>, candidate: OutOfBudgetError) -> OutOfBudgetError {
    match current {
        Some(previous) if previous.failed_level > candidate.failed_level => previous,
        _ => candidate,
    }
}

/// The reservation ledger of one budget hierarchy.
#[derive(Debug, Clone, Default)]
pub struct Ledger {
    levels: BTreeMap<BudgetLevel, LevelState>,
    reservations: BTreeMap<ReservationId, (BudgetPath, u64)>,
    next_id: u64,
    reservations_granted: u64,
    releases_performed: u64,
    bytes_released: u64,
}

impl Ledger {
    /// A ledger with no declared ceilings.
    pub fn new() -> Self {
        Ledger::default()
    }

    /// A ledger with the ceilings of an envelope.
    pub fn with_envelope(envelope: &ResourceEnvelope) -> Self {
        let mut ledger = Ledger::new();
        for limit in envelope.limits() {
            ledger.declare_limit(limit.level, limit.bytes);
        }
        ledger
    }

    /// Declares or replaces the ceiling at a level.
    pub fn declare_limit(&mut self, level: BudgetLevel, bytes: u64) {
        self.levels.entry(level).or_default().limit = Some(bytes);
    }

    /// The ceiling at a level, if one is declared.
    pub fn limit_at(&self, level: BudgetLevel) -> Option<u64> {
        self.levels.get(&level).and_then(|state| state.limit)
    }

    /// The bytes reserved at a level.
    pub fn reserved_at(&self, level: BudgetLevel) -> u64 {
        self.levels.get(&level).map_or(0, |state| state.reserved)
    }

    /// The bytes still available at a level.
    ///
    /// A level with no declared ceiling is unbounded, so its available bytes
    /// are reported as `None`.
    pub fn available_at(&self, level: BudgetLevel) -> Option<u64> {
        let state = self.levels.get(&level)?;
        state.limit.map(|limit| limit.saturating_sub(state.reserved))
    }

    /// The peak bytes reserved at a level.
    pub fn peak_at(&self, level: BudgetLevel) -> u64 {
        self.levels.get(&level).map_or(0, |state| state.peak)
    }

    /// The highest peak across every level.
    pub fn peak(&self) -> u64 {
        self.levels.values().map(|state| state.peak).max().unwrap_or(0)
    }

    /// The bytes still available at a level, or `None` when unbounded.
    ///
    /// This is the `remaining` of the envelope at the given level.
    pub fn remaining(&self, level: BudgetLevel) -> Option<u64> {
        self.available_at(level)
    }

    /// Reserves bytes against a path.
    ///
    /// The reservation is granted only if **every** level on the path can
    /// accommodate it. A refusal names the level that refused, the requested
    /// bytes, the available bytes and the path.
    ///
    /// The arithmetic is checked: a total that would overflow `u64` is
    /// refused rather than wrapped.
    pub fn try_reserve(
        &mut self,
        path: &BudgetPath,
        bytes: u64,
    ) -> Result<ReservationId, OutOfBudgetError> {
        // Check every level before mutating anything: a refusal must leave
        // the accounting untouched. All levels are examined, so the refusal
        // names the *narrowest* level that could not accommodate the
        // request — the most specific cause, and the one whose ceiling the
        // caller must raise.
        let mut failure: Option<OutOfBudgetError> = None;
        for level in path.levels() {
            let state = self.levels.entry(*level).or_default();
            let limit = match state.limit {
                Some(limit) => limit,
                None => continue,
            };
            let total = match state.reserved.checked_add(bytes) {
                Some(total) => total,
                None => {
                    // The arithmetic would overflow. This is refused rather
                    // than wrapped, and it is refused at this level.
                    let available = limit.saturating_sub(state.reserved);
                    failure = Some(narrower(
                        failure,
                        OutOfBudgetError::new(
                            *level,
                            path.clone(),
                            bytes,
                            available,
                            state.reserved,
                        ),
                    ));
                    continue;
                }
            };
            if total > limit {
                let available = limit.saturating_sub(state.reserved);
                failure = Some(narrower(
                    failure,
                    OutOfBudgetError::new(
                        *level,
                        path.clone(),
                        bytes,
                        available,
                        state.reserved,
                    ),
                ));
            }
        }
        if let Some(error) = failure {
            return Err(error);
        }

        // Every level can accommodate it: charge them all.
        for level in path.levels() {
            let state = self.levels.entry(*level).or_default();
            state.reserved += bytes;
            if state.reserved > state.peak {
                state.peak = state.reserved;
            }
        }

        self.next_id += 1;
        let id = ReservationId(self.next_id);
        self.reservations.insert(id, (path.clone(), bytes));
        self.reservations_granted += 1;
        Ok(id)
    }

    /// Reserves bytes only if they fit, reporting success without a refusal.
    ///
    /// The non-failing form of [`Ledger::try_reserve`]: it returns `None`
    /// where the other would return an error.
    pub fn reserve_if_available(
        &mut self,
        path: &BudgetPath,
        bytes: u64,
    ) -> Option<ReservationId> {
        self.try_reserve(path, bytes).ok()
    }

    /// Releases a reservation in full, returning its bytes to every level.
    ///
    /// Returns the bytes released, or `None` when the reservation is not
    /// outstanding.
    pub fn release(&mut self, id: ReservationId) -> Option<u64> {
        let (path, bytes) = self.reservations.remove(&id)?;
        for level in path.levels() {
            if let Some(state) = self.levels.get_mut(level) {
                state.reserved = state.reserved.saturating_sub(bytes);
            }
        }
        self.releases_performed += 1;
        self.bytes_released += bytes;
        Some(bytes)
    }

    /// Releases part of a reservation.
    ///
    /// The released bytes return to every level on the path. A release larger
    /// than the outstanding reservation releases the whole of it.
    pub fn release_partial(
        &mut self,
        id: ReservationId,
        bytes: u64,
    ) -> Option<u64> {
        let (path, outstanding) = self.reservations.get(&id).cloned()?;
        let released = bytes.min(outstanding);
        for level in path.levels() {
            if let Some(state) = self.levels.get_mut(level) {
                state.reserved = state.reserved.saturating_sub(released);
            }
        }
        self.releases_performed += 1;
        self.bytes_released += released;
        if released == outstanding {
            self.reservations.remove(&id);
        } else {
            self.reservations.insert(id, (path, outstanding - released));
        }
        Some(released)
    }

    /// The bytes an outstanding reservation holds.
    pub fn reservation_bytes(&self, id: ReservationId) -> Option<u64> {
        self.reservations.get(&id).map(|(_, bytes)| *bytes)
    }

    /// The number of outstanding reservations.
    pub fn outstanding_reservations(&self) -> usize {
        self.reservations.len()
    }

    /// A snapshot of the accounting.
    pub fn snapshot(&self) -> LedgerSnapshot {
        LedgerSnapshot {
            reserved_by_level: self
                .levels
                .iter()
                .map(|(level, state)| (*level, state.reserved))
                .collect(),
            peak_by_level: self
                .levels
                .iter()
                .map(|(level, state)| (*level, state.peak))
                .collect(),
            outstanding_reservations: self.reservations.len(),
            reservations_granted: self.reservations_granted,
            releases_performed: self.releases_performed,
            bytes_released: self.bytes_released,
        }
    }
}
