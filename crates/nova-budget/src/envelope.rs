//! The hierarchical resource envelope.
//!
//! A budget is a **ceiling**, not a heap. Every level of the hierarchy has a
//! limit, and a reservation is granted only if **every** level on the path can
//! accommodate it (`MEMORY_ENGINE_SPEC.md` §4.1). A refusal at any level
//! refuses the whole request.
//!
//! # The hierarchy
//!
//! ```text
//! process ──► session ──► model ──► layer ──► operation
//! ```
//!
//! The path is modelled as an ordered list of [`BudgetLevel`]s. A path
//! describes *where* a reservation was charged, so a refusal can name the
//! level that refused it and the path it was charged against.
//!
//! # What this crate is not
//!
//! This is **accounting only**. It does not allocate, does not touch an
//! allocator, does not map memory and does not run anything. A reservation
//! here is a *promise* that bytes will be needed, and the ledger's job is to
//! refuse promises that cannot be kept — before the work starts, not after
//! it fails.
//!
//! The distinction matters, and it is the one the project draws throughout:
//! **exhaustion cannot be prevented in general** — it can only be budgeted,
//! detected, degraded and failed safely (`MEMORY_ENGINE_SPEC.md` §4.5).

use std::fmt;

/// A level of the budget hierarchy.
///
/// The order of the variants is the order of the hierarchy, from the widest
/// scope to the narrowest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BudgetLevel {
    /// The whole runtime instance.
    Process,
    /// One agent session.
    Session,
    /// One loaded model artefact.
    Model,
    /// One transformer layer.
    Layer,
    /// One IR operation.
    Operation,
}

impl BudgetLevel {
    /// Every level, from the widest scope to the narrowest.
    pub const ALL: [BudgetLevel; 5] = [
        BudgetLevel::Process,
        BudgetLevel::Session,
        BudgetLevel::Model,
        BudgetLevel::Layer,
        BudgetLevel::Operation,
    ];

    /// The level's name, as it appears in a refusal's path.
    pub const fn as_str(self) -> &'static str {
        match self {
            BudgetLevel::Process => "process",
            BudgetLevel::Session => "session",
            BudgetLevel::Model => "model",
            BudgetLevel::Layer => "layer",
            BudgetLevel::Operation => "operation",
        }
    }

    /// Whether this level is the narrowest one, the operation.
    pub const fn is_operation(self) -> bool {
        matches!(self, BudgetLevel::Operation)
    }
}

impl fmt::Display for BudgetLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A path through the budget hierarchy.
///
/// A reservation names the path it was charged against, so a refusal can
/// report *where* the charge failed and *against which ceilings*.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct BudgetPath {
    levels: Vec<BudgetLevel>,
}

impl BudgetPath {
    /// An empty path.
    pub fn new() -> Self {
        BudgetPath { levels: Vec::new() }
    }

    /// A path through the given levels.
    pub fn of(levels: impl IntoIterator<Item = BudgetLevel>) -> Self {
        BudgetPath {
            levels: levels.into_iter().collect(),
        }
    }

    /// The canonical path of a session-level charge: process, session.
    pub fn session() -> Self {
        BudgetPath::of([BudgetLevel::Process, BudgetLevel::Session])
    }

    /// The canonical path of an operation-level charge: process, session,
    /// operation.
    pub fn operation() -> Self {
        BudgetPath::of([
            BudgetLevel::Process,
            BudgetLevel::Session,
            BudgetLevel::Operation,
        ])
    }

    /// Appends a level to the path.
    pub fn push(mut self, level: BudgetLevel) -> Self {
        self.levels.push(level);
        self
    }

    /// The levels of the path, from the widest scope to the narrowest.
    pub fn levels(&self) -> &[BudgetLevel] {
        &self.levels
    }

    /// Whether the path is empty.
    pub fn is_empty(&self) -> bool {
        self.levels.is_empty()
    }

    /// The narrowest level of the path, if it has one.
    pub fn deepest(&self) -> Option<BudgetLevel> {
        self.levels.last().copied()
    }

    /// Whether the path passes through a level.
    pub fn contains(&self, level: BudgetLevel) -> bool {
        self.levels.contains(&level)
    }
}

impl fmt::Display for BudgetPath {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut first = true;
        for level in &self.levels {
            if !first {
                f.write_str(" -> ")?;
            }
            write!(f, "{}", level)?;
            first = false;
        }
        Ok(())
    }
}

/// A ceiling on the bytes one level of the hierarchy may hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BudgetLimit {
    /// The level the limit applies to.
    pub level: BudgetLevel,
    /// The ceiling, in bytes.
    pub bytes: u64,
}

impl BudgetLimit {
    /// A limit at a level.
    pub fn new(level: BudgetLevel, bytes: u64) -> Self {
        BudgetLimit { level, bytes }
    }
}

/// The ceilings of one budget hierarchy.
///
/// A limit that is not declared for a level is **unbounded** at that level:
/// the reservation is checked only against the levels that do declare a
/// ceiling. This mirrors the engine's rule that a reservation is granted only
/// if *every* level on the path can accommodate it — a level without a
/// ceiling accommodates everything.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ResourceEnvelope {
    limits: Vec<BudgetLimit>,
}

impl ResourceEnvelope {
    /// An envelope with no declared ceiling.
    pub fn new() -> Self {
        ResourceEnvelope::default()
    }

    /// Declares a ceiling at a level, replacing any previous one.
    pub fn with_limit(mut self, level: BudgetLevel, bytes: u64) -> Self {
        self.limits.retain(|limit| limit.level != level);
        self.limits.push(BudgetLimit::new(level, bytes));
        self
    }

    /// The ceiling at a level, if one is declared.
    pub fn limit_at(&self, level: BudgetLevel) -> Option<u64> {
        self.limits
            .iter()
            .find(|limit| limit.level == level)
            .map(|limit| limit.bytes)
    }

    /// The declared limits, in declaration order.
    pub fn limits(&self) -> &[BudgetLimit] {
        &self.limits
    }
}
