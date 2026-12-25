//! nova-mem — Adaptive Memory Residency Engine.
//!
//! Phase B, unit B-1 of the NOVA-AI expansion. Intelligent memory residency
//! for model weights: hot/warm/cold tiers, a residency ledger charged to the
//! [`nova-budget`] hierarchy, and eviction accounting.
//!
//! # Purpose
//!
//! Enable running dense models larger than physical RAM on CPU-only hosts by
//! tracking, per tensor, how many bytes are resident and at which tier, and
//! by refusing or evicting residency when the budget cannot accommodate it.
//!
//! # Residency tiers
//!
//! * [`ResidencyTier::Hot`] — resident in RAM, ready for immediate use.
//! * [`ResidencyTier::Warm`] — resident but eligible for eviction under pressure.
//! * [`ResidencyTier::Cold`] — not resident; must be paged in from storage before use.
//!
//! # The residency ledger
//!
//! [`ResidencyLedger`] wraps a [`nova-budget::Ledger`] and tracks, per tensor,
//! how many bytes are resident at each tier. Changing a tensor's tier reserves
//! bytes against the full budget path (`process → session → model → layer →
//! operation`) **before** the tier change takes effect; eviction releases them.
//! Every byte is budgeted before it is granted; nothing is allocated outside
//! the budget accountant.
//!
//! # Safety boundary
//!
//! No `unsafe`. No `libc`. No external crate beyond the workspace path
//! dependencies. All reservation goes through `nova-budget` pre-flight
//! reservation.

#![forbid(unsafe_code)]

pub mod guard;
pub mod streaming;
pub mod cache;

use std::collections::BTreeMap;

use nova_budget::{BudgetLevel, BudgetPath, Ledger, ReservationId, ResourceEnvelope};
use nova_errors::Diagnostic;

/// The residency tier of a tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ResidencyTier {
    /// Resident in RAM, ready for immediate use.
    #[default]
    Hot,
    /// Resident but eligible for eviction under pressure.
    Warm,
    /// Not resident; must be paged in from storage before use.
    Cold,
}

/// The residency state of one tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorResidency {
    /// Opaque tensor identifier (assigned by the caller; typically the tensor
    /// index in the model directory).
    pub tensor_id: u64,
    /// Current tier.
    pub tier: ResidencyTier,
    /// Resident bytes actually charged to the budget (0 for `Cold`).
    pub resident_bytes: u64,
    /// Full size of the tensor in bytes (allocated when paged in).
    pub allocated_bytes: u64,
    /// The budget reservation backing the resident bytes, if any.
    pub reservation_id: Option<nova_budget::ReservationId>,
    /// Lower numbers are evicted first under pressure.
    pub eviction_priority: u64,
}

/// An eviction event recorded in the ledger.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvictionEvent {
    pub tensor_id: u64,
    pub bytes_freed: u64,
    pub reason: EvictionReason,
}

/// Why a tensor was evicted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvictionReason {
    /// Budget pressure at some level on the path.
    BudgetPressure,
    /// Explicit client request.
    ClientRequest,
    /// Tier downgrade (Hot → Warm → Cold).
    TierDowngrade,
}

/// Policy controlling residency ceilings and eviction behaviour.
#[derive(Debug, Clone, PartialEq)]
pub struct ResidencyPolicy {
    /// Ceiling for hot-resident bytes at the model level.
    pub hot_ceiling_bytes: Option<u64>,
    /// Ceiling for warm-resident bytes at the model level.
    pub warm_ceiling_bytes: Option<u64>,
    /// When warm bytes exceed this fraction of the warm ceiling, evict the
    /// lowest-priority warm tensors (0.0 = never, 1.0 = immediately).
    pub warm_pressure_fraction: f64,
    /// Default eviction priority for newly resident tensors.
    pub default_eviction_priority: u64,
}

impl Default for ResidencyPolicy {
    fn default() -> Self {
        Self {
            hot_ceiling_bytes: None,
            warm_ceiling_bytes: None,
            warm_pressure_fraction: 0.8,
            default_eviction_priority: 1000,
        }
    }
}

/// A refusal from the residency ledger.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResidencyError {
    /// The budget could not accommodate the requested residency.
    OutOfBudget,
    /// The tensor is not tracked by this ledger.
    UnknownTensor,
    /// The requested tier transition is invalid (e.g. Cold → Hot without
    /// bytes).
    InvalidTransition,
    /// A dimension product overflowed `usize`.
    DimensionOverflow,
}

impl std::fmt::Display for ResidencyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ResidencyError::OutOfBudget => write!(f, "residency budget exceeded"),
            ResidencyError::UnknownTensor => write!(f, "unknown tensor id"),
            ResidencyError::InvalidTransition => write!(f, "invalid residency transition"),
            ResidencyError::DimensionOverflow => write!(f, "dimension overflow"),
        }
    }
}

impl std::error::Error for ResidencyError {}

/// The residency ledger: per-tensor tier tracking backed by `nova-budget`.
pub struct ResidencyLedger {
    ledger: Ledger,
    tensors: BTreeMap<u64, TensorResidency>,
    policy: ResidencyPolicy,
    next_tensor_id: u64,
    evictions: Vec<EvictionEvent>,
}

impl ResidencyLedger {
    /// Create a ledger with the given envelope and policy.
    pub fn new(envelope: &ResourceEnvelope, policy: ResidencyPolicy) -> Self {
        Self {
            ledger: Ledger::with_envelope(envelope),
            tensors: BTreeMap::new(),
            policy,
            next_tensor_id: 0,
            evictions: Vec::new(),
        }
    }

    /// Declare a limit at a budget level (delegates to `nova-budget`).
    pub fn declare_limit(&mut self, level: BudgetLevel, bytes: u64) {
        self.ledger.declare_limit(level, bytes);
    }

    /// Register a tensor with a given tier and resident byte count.
    ///
    /// Reserves `bytes` against the budget path before the tier takes effect.
    /// Returns the assigned `tensor_id`.
    pub fn register(
        &mut self,
        path: &BudgetPath,
        tier: ResidencyTier,
        bytes: u64,
    ) -> Result<u64, Diagnostic> {
        let mut reservation_id = None;
        let mut resident_bytes = 0u64;
        if tier != ResidencyTier::Cold && bytes > 0 {
            reservation_id = Some(
                self.ledger
                    .try_reserve(path, bytes)
                    .map_err(|_| Diagnostic::new("NOVA4001", "residency budget exceeded"))?,
            );
            resident_bytes = bytes;
        }
        let id = self.next_tensor_id;
        self.next_tensor_id += 1;
        self.tensors.insert(
            id,
            TensorResidency {
                tensor_id: id,
                tier,
                resident_bytes,
                allocated_bytes: bytes,
                reservation_id,
                eviction_priority: self.policy.default_eviction_priority,
            },
        );
        Ok(id)
    }

    /// Change a tensor's tier, reserving or releasing bytes as needed.
    ///
    /// Moving to a higher-residency tier (Cold → Warm/Hot, Warm → Hot)
    /// reserves additional bytes; moving down releases them. Refuses with
    /// `NOVA4001` if the budget cannot accommodate the increase.
    pub fn set_tier(
        &mut self,
        path: &BudgetPath,
        tensor_id: u64,
        tier: ResidencyTier,
    ) -> Result<(), Diagnostic> {
        let (current_tier, allocated_bytes, current_reservation) = {
            let entry = self
                .tensors
                .get(&tensor_id)
                .ok_or_else(|| Diagnostic::new("NOVA4001", "unknown tensor id"))?;
            (entry.tier, entry.allocated_bytes, entry.reservation_id)
        };
        if current_tier == tier {
            return Ok(());
        }

        let is_resident = |t: ResidencyTier| matches!(t, ResidencyTier::Hot | ResidencyTier::Warm);
        let was_resident = is_resident(current_tier);
        let will_be_resident = is_resident(tier);

        match (was_resident, will_be_resident) {
            // Cold -> resident: page in, allocate against the budget.
            (false, true) => {
                if allocated_bytes > 0 {
                    let reservation_id = self
                        .ledger
                        .try_reserve(path, allocated_bytes)
                        .map_err(|_| Diagnostic::new("NOVA4001", "residency budget exceeded"))?;
                    let entry = self
                        .tensors
                        .get_mut(&tensor_id)
                        .ok_or_else(|| Diagnostic::new("NOVA4001", "unknown tensor id"))?;
                    entry.reservation_id = Some(reservation_id);
                    entry.resident_bytes = allocated_bytes;
                }
            }
            // resident -> Cold: page out, release the budget reservation.
            (true, false) => {
                if let Some(id) = current_reservation {
                    self.ledger.release(id);
                }
                let entry = self
                    .tensors
                    .get_mut(&tensor_id)
                    .ok_or_else(|| Diagnostic::new("NOVA4001", "unknown tensor id"))?;
                entry.reservation_id = None;
                entry.resident_bytes = 0;
            }
            // Hot <-> Warm: no allocation change, only the tier flips.
            (true, true) => {
                let entry = self
                    .tensors
                    .get_mut(&tensor_id)
                    .ok_or_else(|| Diagnostic::new("NOVA4001", "unknown tensor id"))?;
                entry.tier = tier;
                return Ok(());
            }
            // Cold -> Cold is impossible (tier unchanged handled above).
            (false, false) => {
                return Ok(());
            }
        }

        let entry = self
            .tensors
            .get_mut(&tensor_id)
            .ok_or_else(|| Diagnostic::new("NOVA4001", "unknown tensor id"))?;
        entry.tier = tier;
        Ok(())
    }

    /// Evict a tensor entirely (Cold), releasing all resident bytes.
    pub fn evict(&mut self, tensor_id: u64) -> Result<u64, Diagnostic> {
        let bytes;
        {
            let entry = self
                .tensors
                .get(&tensor_id)
                .ok_or_else(|| Diagnostic::new("NOVA4001", "unknown tensor id"))?;
            bytes = entry.resident_bytes;
            if let Some(id) = entry.reservation_id {
                self.ledger.release(id);
            }
        }
        let entry = self
            .tensors
            .get_mut(&tensor_id)
            .ok_or_else(|| Diagnostic::new("NOVA4001", "unknown tensor id"))?;
        entry.tier = ResidencyTier::Cold;
        entry.resident_bytes = 0;
        entry.reservation_id = None;
        self.evictions.push(EvictionEvent {
            tensor_id,
            bytes_freed: bytes,
            reason: EvictionReason::ClientRequest,
        });
        Ok(bytes)
    }

    /// Evict the lowest-priority warm tensor, freeing its bytes.
    pub fn evict_lowest_priority_warm(&mut self) -> Result<Option<u64>, Diagnostic> {
        let candidate = self
            .tensors
            .iter()
            .filter(|(_, e)| e.tier == ResidencyTier::Warm)
            .min_by_key(|(_, e)| e.eviction_priority)
            .map(|(id, _)| *id);
        match candidate {
            Some(id) => {
                let bytes = self.evict(id)?;
                if let Some(event) = self.evictions.last_mut() {
                    event.reason = EvictionReason::BudgetPressure;
                }
                Ok(Some(bytes))
            }
            None => Ok(None),
        }
    }

    /// Release a tensor's reservation entirely and remove it from tracking.
    pub fn release(&mut self, tensor_id: u64) -> Result<u64, Diagnostic> {
        let bytes;
        {
            let entry = self
                .tensors
                .get(&tensor_id)
                .ok_or_else(|| Diagnostic::new("NOVA4001", "unknown tensor id"))?;
            bytes = entry.resident_bytes;
            if let Some(id) = entry.reservation_id {
                self.ledger.release(id);
            }
        }
        self.tensors
            .remove(&tensor_id)
            .map(|e| e.resident_bytes)
            .ok_or_else(|| Diagnostic::new("NOVA4001", "unknown tensor id"))?;
        Ok(bytes)
    }

    /// Release a budget reservation by its identifier, without touching any
    /// tensor entry. Used by the tile cache when an entry is evicted.
    pub fn release_by_id(&mut self, id: ReservationId) -> Result<(), Diagnostic> {
        self.ledger
            .release(id)
            .map(|_| ())
            .ok_or_else(|| Diagnostic::new("NOVA4001", "unknown budget reservation"))
    }

    /// Reserve bytes against a budget path without tracking a tensor entry.
    /// Used by the tile cache before storing a payload chunk.
    pub fn try_reserve_bytes(
        &mut self,
        path: &BudgetPath,
        bytes: u64,
    ) -> Result<ReservationId, Diagnostic> {
        self.ledger
            .try_reserve(path, bytes)
            .map_err(|_| Diagnostic::new("NOVA4001", "residency budget exceeded"))
    }

    /// Resident bytes for a tensor, or 0 if unknown/cold.
    pub fn resident_bytes(&self, tensor_id: u64) -> u64 {
        self.tensors
            .get(&tensor_id)
            .map(|e| e.resident_bytes)
            .unwrap_or(0)
    }

    /// Total resident bytes across all tensors.
    pub fn total_resident_bytes(&self) -> u64 {
        self.tensors.values().map(|e| e.resident_bytes).sum()
    }

    /// Total hot-resident bytes.
    pub fn total_hot_bytes(&self) -> u64 {
        self.tensors
            .values()
            .filter(|e| e.tier == ResidencyTier::Hot)
            .map(|e| e.resident_bytes)
            .sum()
    }

    /// Total warm-resident bytes.
    pub fn total_warm_bytes(&self) -> u64 {
        self.tensors
            .values()
            .filter(|e| e.tier == ResidencyTier::Warm)
            .map(|e| e.resident_bytes)
            .sum()
    }

    /// Whether warm bytes exceed the pressure fraction of the warm ceiling.
    pub fn warm_pressure(&self) -> bool {
        let Some(ceiling) = self.policy.warm_ceiling_bytes else {
            return false;
        };
        if ceiling == 0 {
            return false;
        }
        (self.total_warm_bytes() as f64) / (ceiling as f64) >= self.policy.warm_pressure_fraction
    }

    /// All recorded eviction events.
    pub fn evictions(&self) -> &[EvictionEvent] {
        &self.evictions
    }

    /// Snapshot of the underlying budget ledger.
    pub fn snapshot(&self) -> nova_budget::LedgerSnapshot {
        self.ledger.snapshot()
    }
}

impl Default for ResidencyLedger {
    fn default() -> Self {
        Self::new(&ResourceEnvelope::new(), ResidencyPolicy::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nova_budget::BudgetLevel;

    fn envelope() -> ResourceEnvelope {
        ResourceEnvelope::new()
            .with_limit(BudgetLevel::Session, 1 << 30) // 1 GiB
            .with_limit(BudgetLevel::Model, 1 << 30)
            .with_limit(BudgetLevel::Operation, 1 << 30)
    }

    #[test]
    fn register_and_reserve_hot_bytes() {
        let mut ledger = ResidencyLedger::new(&envelope(), ResidencyPolicy::default());
        let path = BudgetPath::new().push(BudgetLevel::Session);
        let id = ledger.register(&path, ResidencyTier::Hot, 1_000_000).unwrap();
        assert_eq!(ledger.resident_bytes(id), 1_000_000);
        assert_eq!(ledger.total_resident_bytes(), 1_000_000);
        assert_eq!(ledger.total_hot_bytes(), 1_000_000);
    }

    #[test]
    fn tier_downgrade_releases_hot_bytes() {
        let mut ledger = ResidencyLedger::new(&envelope(), ResidencyPolicy::default());
        let path = BudgetPath::new().push(BudgetLevel::Session);
        let id = ledger.register(&path, ResidencyTier::Hot, 1_000_000).unwrap();
        ledger.set_tier(&path, id, ResidencyTier::Warm).unwrap();
        assert_eq!(ledger.total_hot_bytes(), 0);
        assert_eq!(ledger.total_warm_bytes(), 1_000_000);
        assert_eq!(ledger.resident_bytes(id), 1_000_000);
    }

    #[test]
    fn evict_frees_bytes() {
        let mut ledger = ResidencyLedger::new(&envelope(), ResidencyPolicy::default());
        let path = BudgetPath::new().push(BudgetLevel::Session);
        let id = ledger.register(&path, ResidencyTier::Hot, 500_000).unwrap();
        let freed = ledger.evict(id).unwrap();
        assert_eq!(freed, 500_000);
        assert_eq!(ledger.total_resident_bytes(), 0);
        assert_eq!(ledger.evictions().len(), 1);
    }

    #[test]
    fn unknown_tensor_is_refused() {
        let mut ledger = ResidencyLedger::new(&envelope(), ResidencyPolicy::default());
        let path = BudgetPath::new().push(BudgetLevel::Session);
        assert!(ledger.set_tier(&path, 999, ResidencyTier::Warm).is_err());
        assert!(ledger.evict(999).is_err());
    }

    #[test]
    fn warm_pressure_detected() {
        let mut policy = ResidencyPolicy::default();
        policy.warm_ceiling_bytes = Some(100);
        policy.warm_pressure_fraction = 0.5;
        let envelope = ResourceEnvelope::new().with_limit(BudgetLevel::Session, 1 << 30);
        let mut ledger = ResidencyLedger::new(&envelope, policy);
        let path = BudgetPath::new().push(BudgetLevel::Session);
        ledger.register(&path, ResidencyTier::Warm, 60).unwrap();
        assert!(ledger.warm_pressure());
    }

    #[test]
    fn evict_lowest_priority_warm() {
        let mut ledger = ResidencyLedger::new(&envelope(), ResidencyPolicy::default());
        let path = BudgetPath::new().push(BudgetLevel::Session);
        let _a = ledger.register(&path, ResidencyTier::Warm, 100).unwrap();
        let _b = ledger.register(&path, ResidencyTier::Warm, 200).unwrap();
        // b has the same default priority as a; eviction picks the lowest key
        // on tie. Verify at least one warm tensor is evicted.
        let freed = ledger.evict_lowest_priority_warm().unwrap().unwrap();
        assert!(freed > 0);
        assert_eq!(ledger.evictions().len(), 1);
    }
}
