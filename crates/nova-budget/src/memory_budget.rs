//! Central logical memory budget accounting.
//!
//! This module is the first piece of the `P1-02` Global Memory Budget
//! Contract: one authority that every accounted allocation reserves from
//! *before* the allocation happens, and releases when the resource dies.
//!
//! # What it guarantees
//!
//! * Every reservation that goes through the API is tracked.
//! * A new reservation is refused when it would exceed the total budget
//!   (or a per-category limit) - the refusal is a value, not a panic.
//! * The peak of logical reservations is recorded, per budget and per
//!   category.
//! * A reservation is tied to the lifetime of its resource by ownership:
//!   [`MemoryReservation`] releases exactly once, on drop.
//!
//! # What it does not guarantee
//!
//! It is a *logical* budget: it does not allocate, does not measure RSS or
//! PSS, does not control the OS page cache, the allocator or mappings.
//! `Logical Reserved Memory` is not `Observed Physical Memory`. Allocations
//! that never call this API are simply outside its accounting.
//!
//! # Concurrency
//!
//! All state lives behind one `Mutex`; an admission decision and its commit
//! are atomic with respect to other threads. The lock is held only for map
//! updates, never across allocation or I/O.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};

use crate::out_of_budget::MEMORY_BUDGET_EXCEEDED;

/// The class of memory a reservation accounts for.
///
/// The categories mirror the allocation sites identified by the P1-00/P1-01
/// audits. A category is added only when its definition is unambiguous.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MemoryCategory {
    /// F16/F32 weights kept resident by the Standard Loader.
    StandardResidentWeights,
    /// INT8 base weights kept resident by the DART path.
    DartBaseWeights,
    /// File-backed residual tiles held in DART tile caches.
    DartResidualTiles,
    /// Primary KV cache pages.
    KvPrimaryPages,
    /// Duplicate/staging KV buffers (for example the engine's working copy).
    KvDuplicatePages,
    /// Whole-image buffer used while validating a `.nvm` container.
    LoaderInputBuffer,
    /// Per-tensor buffers between storage and resident weights.
    TensorStaging,
    /// Forward-pass activation memory.
    Activation,
    /// Kernel scratch/workspace.
    KernelWorkspace,
    /// Metadata and runtime bookkeeping.
    RuntimeMetadata,
    /// Any other allocation that is explicitly accounted.
    OtherAccounted,
}

impl MemoryCategory {
    /// Every category, in declaration order.
    pub const ALL: [MemoryCategory; 11] = [
        MemoryCategory::StandardResidentWeights,
        MemoryCategory::DartBaseWeights,
        MemoryCategory::DartResidualTiles,
        MemoryCategory::KvPrimaryPages,
        MemoryCategory::KvDuplicatePages,
        MemoryCategory::LoaderInputBuffer,
        MemoryCategory::TensorStaging,
        MemoryCategory::Activation,
        MemoryCategory::KernelWorkspace,
        MemoryCategory::RuntimeMetadata,
        MemoryCategory::OtherAccounted,
    ];

    /// A stable human-readable label (used by diagnostics and reports).
    pub const fn label(self) -> &'static str {
        match self {
            MemoryCategory::StandardResidentWeights => "standard-resident-weights",
            MemoryCategory::DartBaseWeights => "dart-base-weights",
            MemoryCategory::DartResidualTiles => "dart-residual-tiles",
            MemoryCategory::KvPrimaryPages => "kv-primary-pages",
            MemoryCategory::KvDuplicatePages => "kv-duplicate-pages",
            MemoryCategory::LoaderInputBuffer => "loader-input-buffer",
            MemoryCategory::TensorStaging => "tensor-staging",
            MemoryCategory::Activation => "activation",
            MemoryCategory::KernelWorkspace => "kernel-workspace",
            MemoryCategory::RuntimeMetadata => "runtime-metadata",
            MemoryCategory::OtherAccounted => "other-accounted",
        }
    }
}

impl fmt::Display for MemoryCategory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// The static configuration of a [`MemoryBudget`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryBudgetConfig {
    /// The logical upper bound of accounted allocations.
    pub total_bytes: u64,
    /// Bytes kept unallocatable (safety margin); `available = total - headroom - reserved`.
    pub reserved_headroom_bytes: u64,
    /// Optional per-category ceilings (each is also bounded by the total).
    pub category_limits: BTreeMap<MemoryCategory, u64>,
}

impl MemoryBudgetConfig {
    /// A configuration with the whole budget available and no category limits.
    pub fn new(total_bytes: u64) -> Self {
        MemoryBudgetConfig {
            total_bytes,
            reserved_headroom_bytes: 0,
            category_limits: BTreeMap::new(),
        }
    }

    /// Keeps `bytes` of the total unallocatable.
    pub fn with_headroom(mut self, bytes: u64) -> Self {
        self.reserved_headroom_bytes = bytes;
        self
    }

    /// Declares a ceiling for one category.
    pub fn with_category_limit(mut self, category: MemoryCategory, bytes: u64) -> Self {
        self.category_limits.insert(category, bytes);
        self
    }

    /// The largest total that can be reserved: `total - headroom`.
    pub fn effective_limit(&self) -> u64 {
        self.total_bytes.saturating_sub(self.reserved_headroom_bytes)
    }
}

/// Why a reservation was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemoryBudgetError {
    /// The reservation would exceed the effective total budget.
    OutOfBudget {
        /// The requested category.
        category: MemoryCategory,
        /// The requested bytes.
        requested_bytes: u64,
        /// The bytes reserved at refusal time.
        current_reserved: u64,
        /// The effective total limit.
        budget_limit: u64,
    },
    /// The reservation would exceed the category's own ceiling.
    CategoryLimit {
        /// The requested category.
        category: MemoryCategory,
        /// The requested bytes.
        requested_bytes: u64,
        /// The category's current bytes.
        current_category: u64,
        /// The category's ceiling.
        category_limit: u64,
    },
    /// The arithmetic would overflow `u64`; refused rather than wrapped.
    Overflow {
        /// The bytes reserved at refusal time.
        current_reserved: u64,
        /// The requested bytes.
        requested_bytes: u64,
    },
}

impl MemoryBudgetError {
    /// The registered error code (same family as the ledger's refusals).
    pub const fn code(&self) -> &'static str {
        MEMORY_BUDGET_EXCEEDED
    }
}

impl fmt::Display for MemoryBudgetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MemoryBudgetError::OutOfBudget { category, requested_bytes, current_reserved, budget_limit } => write!(
                f,
                "memory budget exceeded: category {category} requested {requested_bytes} B; reserved {current_reserved} B of {budget_limit} B"
            ),
            MemoryBudgetError::CategoryLimit { category, requested_bytes, current_category, category_limit } => write!(
                f,
                "memory category limit exceeded: category {category} requested {requested_bytes} B; category has {current_category} B of {category_limit} B"
            ),
            MemoryBudgetError::Overflow { current_reserved, requested_bytes } => write!(
                f,
                "memory budget arithmetic overflow: reserved {current_reserved} B + requested {requested_bytes} B does not fit u64"
            ),
        }
    }
}

impl std::error::Error for MemoryBudgetError {}

/// A point-in-time view of a [`MemoryBudget`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryBudgetSnapshot {
    /// The configured total.
    pub total_budget_bytes: u64,
    /// The configured headroom.
    pub reserved_headroom_bytes: u64,
    /// Bytes currently reserved.
    pub current_reserved_bytes: u64,
    /// Highest total ever reserved.
    pub peak_reserved_bytes: u64,
    /// `effective_limit - current_reserved`.
    pub available_bytes: u64,
    /// Current bytes per category.
    pub current_by_category: BTreeMap<MemoryCategory, u64>,
    /// Peak bytes per category.
    pub peak_by_category: BTreeMap<MemoryCategory, u64>,
    /// Reservations alive right now.
    pub active_reservations: usize,
    /// Reservations granted since creation (including released ones).
    pub reservations_granted: u64,
    /// Reservations refused since creation.
    pub rejected_reservations: u64,
    /// Releases performed since creation.
    pub releases_performed: u64,
    /// Total bytes released since creation.
    pub bytes_released: u64,
    /// Internal accounting anomalies (must stay zero).
    pub accounting_errors: u64,
}

impl MemoryBudgetSnapshot {
    /// The effective limit (`total - headroom`).
    pub fn effective_limit(&self) -> u64 {
        self.total_budget_bytes.saturating_sub(self.reserved_headroom_bytes)
    }
}

#[derive(Debug)]
struct State {
    config: MemoryBudgetConfig,
    current_total: u64,
    peak_total: u64,
    current_by_category: BTreeMap<MemoryCategory, u64>,
    peak_by_category: BTreeMap<MemoryCategory, u64>,
    next_id: u64,
    active: usize,
    granted: u64,
    rejected: u64,
    releases: u64,
    bytes_released: u64,
    accounting_errors: u64,
}

#[derive(Debug)]
struct Shared {
    state: Mutex<State>,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        // The accounting state is a set of plain integer updates under the
        // lock; if a thread panicked while holding it, recovering the inner
        // state keeps the budget usable and the anomaly visible in
        // `accounting_errors` only if a real inconsistency exists.
        self.state.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn release(&self, category: MemoryCategory, bytes: u64) {
        let mut state = self.lock();
        state.releases = state.releases.saturating_add(1);
        state.bytes_released = state.bytes_released.saturating_add(bytes);
        state.active = state.active.saturating_sub(1);
        match state.current_total.checked_sub(bytes) {
            Some(value) => state.current_total = value,
            None => {
                state.accounting_errors = state.accounting_errors.saturating_add(1);
                state.current_total = 0;
            }
        }
        let mut category_anomaly = false;
        match state.current_by_category.get_mut(&category) {
            Some(entry) => match entry.checked_sub(bytes) {
                Some(value) => *entry = value,
                None => {
                    *entry = 0;
                    category_anomaly = true;
                }
            },
            None => category_anomaly = true,
        }
        if category_anomaly {
            state.accounting_errors = state.accounting_errors.saturating_add(1);
        }
    }
}

/// A shared logical memory budget.
///
/// Cloning the budget shares the same accounting state (cheap `Arc` clone);
/// it is the way to let several components (loader, DART caches, KV) charge
/// one budget.
#[derive(Debug, Clone)]
pub struct MemoryBudget {
    shared: Arc<Shared>,
}

impl MemoryBudget {
    /// A budget with `total_bytes` and no headroom or category limits.
    pub fn new(total_bytes: u64) -> Self {
        Self::with_config(MemoryBudgetConfig::new(total_bytes))
    }

    /// A budget with an explicit configuration.
    pub fn with_config(config: MemoryBudgetConfig) -> Self {
        MemoryBudget {
            shared: Arc::new(Shared {
                state: Mutex::new(State {
                    config: config.clone(),
                    current_total: 0,
                    peak_total: 0,
                    current_by_category: BTreeMap::new(),
                    peak_by_category: BTreeMap::new(),
                    next_id: 0,
                    active: 0,
                    granted: 0,
                    rejected: 0,
                    releases: 0,
                    bytes_released: 0,
                    accounting_errors: 0,
                }),
            }),
        }
    }

    /// The configuration this budget was created with.
    pub fn config(&self) -> MemoryBudgetConfig {
        self.shared.lock().config.clone()
    }

    /// The bytes still reservable (`effective_limit - current`).
    pub fn available(&self) -> u64 {
        let state = self.shared.lock();
        state.config.effective_limit().saturating_sub(state.current_total)
    }

    /// Reserves `bytes` in `category`, or refuses with a structured error.
    ///
    /// The reservation is atomic with the admission decision: either the
    /// bytes are charged and a guard is returned, or nothing changed.
    /// A zero-byte reservation is accepted and charged nothing.
    pub fn try_reserve(
        &self,
        category: MemoryCategory,
        bytes: u64,
    ) -> Result<MemoryReservation, MemoryBudgetError> {
        let mut state = self.shared.lock();
        let effective_limit = state.config.effective_limit();
        let new_total = match state.current_total.checked_add(bytes) {
            Some(value) => value,
            None => {
                state.rejected = state.rejected.saturating_add(1);
                return Err(MemoryBudgetError::Overflow {
                    current_reserved: state.current_total,
                    requested_bytes: bytes,
                });
            }
        };
        if new_total > effective_limit {
            state.rejected = state.rejected.saturating_add(1);
            return Err(MemoryBudgetError::OutOfBudget {
                category,
                requested_bytes: bytes,
                current_reserved: state.current_total,
                budget_limit: effective_limit,
            });
        }
        if let Some(limit) = state.config.category_limits.get(&category).copied() {
            let current = state.current_by_category.get(&category).copied().unwrap_or(0);
            let new_category = match current.checked_add(bytes) {
                Some(value) => value,
                None => {
                    state.rejected = state.rejected.saturating_add(1);
                    return Err(MemoryBudgetError::Overflow {
                        current_reserved: current,
                        requested_bytes: bytes,
                    });
                }
            };
            if new_category > limit {
                state.rejected = state.rejected.saturating_add(1);
                return Err(MemoryBudgetError::CategoryLimit {
                    category,
                    requested_bytes: bytes,
                    current_category: current,
                    category_limit: limit,
                });
            }
        }

        // Commit: the decision and the charge happened under one lock.
        state.current_total = new_total;
        state.peak_total = state.peak_total.max(new_total);
        let entry = state.current_by_category.entry(category).or_insert(0);
        *entry = entry.saturating_add(bytes);
        let category_now = *entry;
        let peak = state.peak_by_category.entry(category).or_insert(0);
        *peak = (*peak).max(category_now);
        state.next_id = state.next_id.saturating_add(1);
        let id = state.next_id;
        state.granted = state.granted.saturating_add(1);
        state.active = state.active.saturating_add(1);

        Ok(MemoryReservation {
            id,
            category,
            bytes,
            shared: Arc::clone(&self.shared),
        })
    }

    /// A consistent snapshot of the accounting.
    pub fn snapshot(&self) -> MemoryBudgetSnapshot {
        let state = self.shared.lock();
        MemoryBudgetSnapshot {
            total_budget_bytes: state.config.total_bytes,
            reserved_headroom_bytes: state.config.reserved_headroom_bytes,
            current_reserved_bytes: state.current_total,
            peak_reserved_bytes: state.peak_total,
            available_bytes: state.config.effective_limit().saturating_sub(state.current_total),
            current_by_category: state.current_by_category.clone(),
            peak_by_category: state.peak_by_category.clone(),
            active_reservations: state.active,
            reservations_granted: state.granted,
            rejected_reservations: state.rejected,
            releases_performed: state.releases,
            bytes_released: state.bytes_released,
            accounting_errors: state.accounting_errors,
        }
    }
}

/// An outstanding charge on a [`MemoryBudget`].
///
/// The guard owns its charge: it cannot be cloned, so a charge cannot be
/// released twice, and it is released exactly once when dropped.
#[derive(Debug)]
pub struct MemoryReservation {
    id: u64,
    category: MemoryCategory,
    bytes: u64,
    shared: Arc<Shared>,
}

impl MemoryReservation {
    /// The reservation's numeric identifier.
    pub const fn id(&self) -> u64 {
        self.id
    }

    /// The category it was charged in.
    pub const fn category(&self) -> MemoryCategory {
        self.category
    }

    /// The bytes it holds.
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl Drop for MemoryReservation {
    fn drop(&mut self) {
        self.shared.release(self.category, self.bytes);
    }
}
