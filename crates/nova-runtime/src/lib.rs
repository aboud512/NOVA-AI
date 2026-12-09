//! The runtime core, the memory-engine foundation and the graph runner
//! (Phase 4, units P4-W1 and P4-W2).
//!
//! # What this crate is
//!
//! The runtime that executes NOVA IR modules (`RUNTIME_SPEC.md`) and
//! the **bytes half** of the memory budget it charges against
//! (`MEMORY_ENGINE_SPEC.md`). The **accounting half already exists** —
//! `nova-budget` owns the hierarchy, the pre-flight reservation
//! discipline and the structured refusal — and is *used*, never rebuilt.
//! This crate adds the other half: the allocator families that hand out
//! memory, the runtime core's state, the NOVA ABI v0's **semantic
//! contract**, and the **graph runner** that walks a module's region
//! tree in its execution zones.
//!
//! # What this crate does not do
//!
//! * **No engine, no kernel, no thread, no scheduler.** The runner
//!   dispatches *structurally*: the operations are accounted, budgeted
//!!   and traced, but no value is computed and no job is scheduled.
//! * **No ABI binary surface.** `extern "C"`, System V register classes
//!   and pointer descriptors cannot exist under the project's no-libc /
//!   no-`unsafe` rules; `abi.rs` delivers the semantic contract only
//!   (`STATE.md` `O-phase4-01`).
//! * **No `mmap`.** The file-backed streaming weight arena (`weight_arena`)
//!   and the paged KV cache (`kv_cache`, both `P4-W3`) stream via
//!   `std::fs`/`std::io`; no memory mapping is used.
//! * **No measurement.** The counters are the runtime's own bookkeeping;
//!   the harness hook is an API, and nothing is timed here.
//! * **No `.nir` file.** The runtime consumes a validated module in
//!   memory.

#![forbid(unsafe_code)]
#![deny(missing_debug_implementations)]

pub mod abi;
pub mod aligned;
pub mod allocator;
pub mod arena;
pub mod cancel;
pub mod fallback;
pub mod metrics;
pub mod pool;
pub mod prefetch;
pub mod resources;
pub mod runner;
pub mod safepoint;
pub mod scratch;
pub mod teardown;
pub mod trace;
pub mod kv_cache;
pub mod memory_pressure;
pub mod weight_arena;

use nova_budget::ResourceEnvelope;
use nova_errors::Diagnostic;
use nova_ir::Module;

pub use abi::{
    AbiHandle, AbiVersion, Descriptor, DescriptorError, HandleTable, ABI_MAJOR, ABI_MINOR, ABI_NAME,
    ABI_MISMATCH, GUARANTEED_ALIGNMENT, MAX_DESCRIPTOR_BYTES,
};
pub use allocator::{Allocator, AllocatorKind, ReservationHandle};
pub use cancel::Cancellation;
pub use kv_cache::{EXCESSIVE_EVICTION, KvCache, KvCacheConfig, KVQuant, KVDtype, PageId, PageState};
pub use metrics::Metrics;
pub use resources::ResourceRegistry;
pub use runner::{OpExecutor, RecordingExecutor, RunError, RunReport, Runner, Zone};
pub use teardown::{RunSummary, TeardownReport};
pub use trace::{Event, EventKind, Trace};
pub use weight_arena::{
    ARTEFACT_HASH_MISMATCH, BAD_MAGIC, CHECKSUM_MISMATCH, TRUNCATED, UNSUPPORTED_VERSION,
    WeightArena,
};
pub use memory_pressure::{
    Degradation, MemoryPressure, PressureRequest, PressureStatus, QuantScheme, MEMORY_PRESSURE,
};

/// The registered code of a capability refusal (`NOVA3002`
/// `capability_not_granted`).
pub const CAPABILITY_NOT_GRANTED: &str = "NOVA3002";

/// The runtime core: a validated module and the allocator it charges.
#[derive(Debug)]
pub struct Runtime {
    module: Module,
    allocator: Allocator,
}

impl Runtime {
    /// Loads a module into the runtime.
    ///
    /// The module is validated **before** the runtime accepts it; the
    /// validator's diagnostics are returned unchanged. Nothing is
    /// allocated and no byte is reserved by loading.
    pub fn load_and_validate(
        module: Module,
        envelope: &ResourceEnvelope,
    ) -> Result<Runtime, Vec<Diagnostic>> {
        nova_ir::validate(&module)?;
        Ok(Runtime {
            module,
            allocator: Allocator::new(envelope),
        })
    }

    /// The loaded module.
    pub fn module(&self) -> &Module {
        &self.module
    }

    /// The allocator.
    pub fn allocator(&self) -> &Allocator {
        &self.allocator
    }

    /// The allocator, mutably.
    pub fn allocator_mut(&mut self) -> &mut Allocator {
        &mut self.allocator
    }

    /// The counters.
    pub fn metrics(&self) -> &Metrics {
        self.allocator.metrics()
    }

    /// Runs the module through the graph runner.
    ///
    /// The runner dispatches **structurally**: the operations are
    /// budgeted, dispatched and traced, but no engine computes a value
    /// and no job is scheduled. The runner borrows the runtime's
    /// allocator — there is **one** accountant — and returns the run's
    /// report.
    pub fn run<E: OpExecutor>(
        &mut self,
        cancellation: Cancellation,
        executor: E,
    ) -> Result<RunReport, RunError> {
        let module = &self.module;
        let mut runner = Runner::new(&mut self.allocator, cancellation, executor, None, None, None);
        runner.run(module)
    }

    /// Checks the module's capability manifest against the session's
    /// grants (`RUNTIME_SPEC.md` §7).
    ///
    /// The runtime checks the manifest **before** execution starts; an
    /// effect the session does not grant is refused with `NOVA3002`.
    pub fn check_capabilities(&self, grants: &nova_session::Grants) -> Result<(), Diagnostic> {
        let missing = grants.missing(
            &self
                .module
                .capabilities
                .effects
                .iter()
                .copied()
                .collect::<Vec<_>>(),
        );
        if missing.is_empty() {
            return Ok(());
        }
        let names: Vec<String> = missing.iter().map(|effect| effect.as_str().to_owned()).collect();
        Err(Diagnostic::new(
            CAPABILITY_NOT_GRANTED,
            format!(
                "the module requires the effects {} that the session does not grant",
                names.join(", ")
            ),
        )
        .with_path("module.capabilities.effects".to_owned())
        .with_hint("Request a wider grant or narrow the module.".to_owned()))
    }
}
