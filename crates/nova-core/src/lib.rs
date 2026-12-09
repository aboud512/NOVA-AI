//! `nova-core` — the audited OS boundary of NOVA AI.
//!
//! # What this crate is
//!
//! The **only** component permitted to touch the operating system directly
//! (`ARCHITECTURE.md` §3.5, §10 — "Any → OS: Only `nova_core` → libc";
//! `ADR-0002` §2.2; `ADR-0007` §2.4; `ADR-0010` §2.2; `PROJECT_SPEC.md` X6;
//! `SECURITY_MODEL.md` §5, §7, §10). Everything else in the workspace reads
//! the host through this crate: the hardware profile, the memory-pressure
//! prober, the weight arena, the benchmark harness.
//!
//! # What this crate is not
//!
//! **No business logic lives here.** No hardware-profile classification, no
//! tier selection, no degradation ladder, no benchmark parsing, no fallback
//! policy, no HP-SKY assignment. This crate returns raw data — strings,
//! bytes, `u64` — and callers decide what the data means.
//!
//! # The rules
//!
//! * No `unsafe` anywhere in this crate.
//! * No external crate; only `std`.
//! * No `libc`.
//! * The only direct OS interfaces anywhere in `nova-core/src` are the
//!   four this crate exists to own: `/proc/*`, `/sys/*`,
//!   `std::process::Command`, and `std::fs::*`. The workspace-boundary test
//!   (`tests/boundary.rs`) fails if any other crate reaches around this
//!   boundary.
//! * Error handling: a fact that cannot be read is `None` — never guessed.
//!
//! # Layout
//!
//! * [`procfs`] — raw readers of `/proc/*` (cpuinfo, meminfo, version, nproc,
//!   `VmRSS` from `/proc/self/status`).
//! * [`cgroup`] — raw cgroup v2 readers (`memory.max`/`memory.current`/`memory.high`/
//!   `memory.events`), cgroup v1 fallback readers, and the pure parsers behind
//!   them (`parse_memory_*`, `parse_vmrss_kb`, `parse_v1_*`).
//! * [`sysfs`] — raw readers of `/sys/devices/system/cpu/*` (cache attributes).
//! * [`cmd`] — subprocess output capture (`std::process::Command`).
//! * [`fs`] — byte-level filesystem primitives (`std::fs`).
//! * [`env`] — environment-variable reads; every `std::env::var*` call in
//!   the workspace lives here.

#![forbid(unsafe_code)]
#![deny(missing_debug_implementations)]

pub mod cmd;
pub mod cgroup;
pub mod env;
pub mod fs;
pub mod procfs;
pub mod sysfs;

pub use cgroup::MemoryEvents;
