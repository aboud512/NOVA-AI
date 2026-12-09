//! The region-kind registry (`NOVA_IR_SPEC.md` §5, `ADR-0019` §2).
//!
//! The IR is organised into regions. There are **six** published kinds —
//! `tensor_graph`, `control_region`, `train_loop`, `orchestration`,
//! `data_source` and `safepoint` — and this module is their executable
//! registry. A seventh kind may exist only by a superseding ADR.
//!
//! # What each entry records
//!
//! The *rights* of a region kind — what it may contain and what it must
//! declare — and its *constraints*: whether a static bound is mandatory
//! (`control_region`), how deep nesting may go (the published cap is 4,
//! the same value `nova-capabilities` exposes as `MAX_REGION_NESTING`),
//! and whether the kind may declare resource charges and safepoint
//! markers. These are the **declarative** rules of the container format
//! and the validator; nothing here executes or reserves memory.

/// The published nesting ceiling for regions.
///
/// Mirrors the published constraint `max_region_nesting`
/// (`AGENT_CAPABILITY_DISCOVERY_SPEC.md` §3.5). The value is duplicated
/// deliberately: the IR crate does not depend on `nova-capabilities`,
/// and the two published constants are checked to agree by test.
pub const MAX_REGION_NESTING: u32 = 4;

/// One of the six published region kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RegionKind {
    /// Pure tensor computation — the bulk of the IR. No control flow.
    TensorGraph,
    /// A bounded loop or branch. Every loop carries `bound` and
    /// `budget_charge`.
    ControlRegion,
    /// The structure of a training step. First-class, not a generic loop.
    TrainLoop,
    /// Engine-level sequencing: model load, prefill, decode, checkpoint.
    Orchestration,
    /// A declarative dataset specification — never its contents.
    DataSource,
    /// A cancellation / pause marker. A marker inside any region.
    Safepoint,
}

impl RegionKind {
    /// The name as it appears in a document.
    pub const fn as_str(self) -> &'static str {
        match self {
            RegionKind::TensorGraph => "tensor_graph",
            RegionKind::ControlRegion => "control_region",
            RegionKind::TrainLoop => "train_loop",
            RegionKind::Orchestration => "orchestration",
            RegionKind::DataSource => "data_source",
            RegionKind::Safepoint => "safepoint",
        }
    }

    /// The region's descriptor from [`REGION_SPECS`].
    pub fn spec(self) -> &'static RegionSpec {
        REGION_SPECS
            .iter()
            .find(|spec| spec.kind == self)
            .expect("every region kind has a descriptor")
    }

    /// Whether the kind may contain a `safepoint` marker.
    ///
    /// Every region may contain safepoint markers (`NOVA_IR_SPEC.md` §5.5);
    /// a `safepoint` is itself the marker and cannot nest one.
    pub const fn permits_safepoints(self) -> bool {
        !matches!(self, RegionKind::Safepoint)
    }
}

/// The metadata of a region kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegionSpec {
    /// The kind.
    pub kind: RegionKind,
    /// The published name of the kind.
    pub name: &'static str,
    /// One sentence, in the published vocabulary.
    pub purpose: &'static str,
    /// Whether the kind may carry control flow.
    pub carries_control: bool,
    /// Whether a static `bound` is mandatory for the kind.
    pub requires_static_bound: bool,
    /// Whether a `budget_charge` is mandatory for the kind.
    pub requires_budget_charge: bool,
    /// Whether the kind may declare resources.
    pub declares_resources: bool,
    /// Whether the kind may contain nested regions.
    pub nests: bool,
    /// The published maximum nesting of regions of this kind.
    pub max_nesting: u32,
}

/// The six published regions, in the order the spec lists them.
pub const REGION_SPECS: [RegionSpec; 6] = [
    RegionSpec {
        kind: RegionKind::TensorGraph,
        name: "tensor_graph",
        purpose: "Pure tensor computation in straight-line dataflow; no control flow.",
        carries_control: false,
        requires_static_bound: false,
        requires_budget_charge: true,
        declares_resources: true,
        nests: false,
        max_nesting: 1,
    },
    RegionSpec {
        kind: RegionKind::ControlRegion,
        name: "control_region",
        purpose: "A bounded loop or branch; every loop carries bound and budget_charge.",
        carries_control: true,
        requires_static_bound: true,
        requires_budget_charge: true,
        declares_resources: true,
        nests: true,
        max_nesting: MAX_REGION_NESTING,
    },
    RegionSpec {
        kind: RegionKind::TrainLoop,
        name: "train_loop",
        purpose: "The structure of a training step: forward, backward, optimizer, checkpoint.",
        carries_control: true,
        requires_static_bound: false, // bounded by the declared steps, not a fresh bound
        requires_budget_charge: true,
        declares_resources: true,
        nests: true,
        max_nesting: MAX_REGION_NESTING,
    },
    RegionSpec {
        kind: RegionKind::Orchestration,
        name: "orchestration",
        purpose: "Engine-level sequencing of stages with explicit resource acquisition.",
        carries_control: true,
        requires_static_bound: false, // bounded by the stages' wall
        requires_budget_charge: true,
        declares_resources: true,
        nests: true,
        max_nesting: MAX_REGION_NESTING,
    },
    RegionSpec {
        kind: RegionKind::DataSource,
        name: "data_source",
        purpose: "A declarative specification of a streamed dataset — never its contents.",
        carries_control: false,
        requires_static_bound: false,
        requires_budget_charge: true,
        declares_resources: true,
        nests: false,
        max_nesting: 1,
    },
    RegionSpec {
        kind: RegionKind::Safepoint,
        name: "safepoint",
        purpose: "A marker at which execution may be suspended for cancellation and budget checks.",
        carries_control: false,
        requires_static_bound: false,
        requires_budget_charge: false,
        declares_resources: false,
        nests: false,
        max_nesting: 1,
    },
];

/// The names of the six kinds, in published order; convenience for tables.
pub const REGION_NAMES: [&str; 6] = [
    "tensor_graph",
    "control_region",
    "train_loop",
    "orchestration",
    "data_source",
    "safepoint",
];
