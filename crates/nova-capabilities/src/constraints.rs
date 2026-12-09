//! The constraint catalogue.
//!
//! These are the values the **validator actually enforces**
//! (`AGENT_CAPABILITY_DISCOVERY_SPEC.md` §3.5). Publishing them lets an
//! agent shape a valid request on the first attempt instead of discovering a
//! limit through an error.
//!
//! # One source of truth
//!
//! The constants below are the values the document publishes **and** the
//! values the validator will enforce (`nova-validate`, W6). There is one
//! definition, and the document is rendered from it — so the catalogue cannot
//! publish a limit the validator does not enforce, which the discovery
//! specification forbids (§6).
//!
//! # The one machine-dependent constraint
//!
//! Every constraint here is a platform constant, with one exception:
//! `max_threads`. The published ceiling is 4, but a request may never ask
//! for more parallelism than the host actually has. The effective value is
//! therefore `min(published ceiling, detected logical threads)`, and on the
//! reference machine — 4 logical threads — it is exactly 4.

/// The largest loop bound a control region may declare.
pub const MAX_CONTROL_BOUND: u64 = 1_048_576;

/// The deepest region nesting the validator accepts.
pub const MAX_REGION_NESTING: u32 = 4;

/// The largest number of graph nodes a request may declare.
pub const MAX_GRAPH_NODES: usize = 100_000;

/// The largest request document the validator accepts, in bytes.
pub const MAX_REQUEST_BYTES: usize = 16_777_216;

/// The largest number of events buffered per request before overflow is
/// reported.
pub const MAX_EVENTS_BUFFERED: usize = 4_096;

/// The thread count used when a request declares none.
pub const DEFAULT_THREADS: u32 = 2;

/// The lowest execution tier any request may name.
pub const MIN_TIER: &str = "scalar";

/// The largest prefetch depth a data source may declare.
pub const DATA_SOURCE_MAX_PREFETCH: u32 = 8;

/// The note the constraint block carries.
pub const NOTES: &str = "Loop bounds and nesting are hard limits enforced by the validator.";

/// The published ceiling on the thread count a request may declare.
///
/// This is the platform constant the validator enforces. The **effective**
/// ceiling on a given machine is `min(MAX_THREADS, logical threads)`; see
/// [`max_threads`].
pub const MAX_THREADS: u32 = 4;

/// The effective ceiling on the thread count on a machine with the given
/// number of logical threads.
///
/// The published ceiling is never exceeded, and the machine's own thread
/// count is never exceeded. On the reference machine — 4 logical threads —
/// the two agree and the effective ceiling is 4.
pub fn max_threads(logical_threads: u32) -> u32 {
    MAX_THREADS.min(logical_threads)
}
