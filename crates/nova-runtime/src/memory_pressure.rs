//! Memory-pressure management and the degradation ladder (`MEMORY_ENGINE_SPEC.md` §5).
//!
//! The runtime watches available memory and, when it falls below a declared
//! threshold, walks down a fixed degradation ladder (D1..D5). Every step is
//! reported as a `nova.events/1` warning event carrying `NOVA4014`, never
//! silently. When the ladder is exhausted, the affected work is refused with
//! `NOVA4001` / `NOVA4021` before any allocation.
//!
//! # Detection
//!
//! Available RAM is read from `/proc/meminfo` (`MemAvailable`) together with
//! `MemTotal`. When `available * 100 / total` falls below the threshold
//! (default 20%), the system is considered to be under memory pressure.
//!
//! A cgroup memory limit may **independently** indicate pressure: when the
//! group's headroom `(max − current) * 100 / max` falls below
//! [`CGROUP_HEADROOM_THRESHOLD_PERCENT`], the system is considered under
//! pressure even if meminfo looks calm. The two figures are always kept
//! separate and reported side by side — never merged into one number, never
//! smoothed over (`MEMORY_ENGINE_SPEC.md` §5.1). The constant is a
//! **proposed** policy parameter of the same rank as
//! `DEFAULT_THRESHOLD_PERCENT`; the spec §5.1 table is not amended.
//!
//! Cgroup v2 (`memory.max`, `memory.current`, `memory.high`, `memory.events`)
//! is preferred; cgroup v1 is read as a fallback
//! (`memory.limit_in_bytes`, `memory.usage_in_bytes`, `memory.failcnt`).
//! A cgroup whose limit is the literal `"max"` (no limit) contributes
//! **nothing** — it is an absent source, not pressure and not headroom.
//! Process-level `VmRSS` (`/proc/self/status`) is reported alongside for
//! observability only; it is not pressure feedback.
//!
//! Engine-internal signals from the spec §5.1 table (budget utilisation
//! ratio, pool miss rate, allocation rate, weight-arena page-fault rate)
//! are **not implemented** — they require instrumenting the allocation
//! path and are recorded as an open work item.
//!
//! The budget accountant's available session bytes are reported alongside
//! the system figure; the two are kept separate and never smoothed over
//! (`MEMORY_ENGINE_SPEC.md` §5.1).
//!
//! # The ladder
//!
//! | Step | Action |
//! |---|---|
//! | D1 | Drop prefetch |
//! | D2 | Shrink batch size |
//! | D3 | Reduce context length |
//! | D4 | Switch quantisation to a coarser scheme |
//! | D5 | Refuse with `NOVA4001` / `NOVA4021` |
//!
//! Each step that is taken emits one `budget_warning` event (code `NOVA4014`)
//! naming what changed. A request that cannot be degraded any further is
//! refused before any byte is reserved.
//!
//! # No measurement
//!
//! This unit performs no timing and makes no performance claim. Events carry
//! only monotonic offsets (`at_ms`) supplied by a caller-provided clock.

#![forbid(unsafe_code)]

use nova_budget::{BudgetLevel, BudgetPath, Ledger};
use nova_errors::Diagnostic;
use nova_events::{EventKind, EventSpec, EventStream};

/// The registered code of a memory-pressure advisory (`NOVA4014`
/// `memory_pressure`).
pub const MEMORY_PRESSURE: &str = "NOVA4014";

/// The default pressure threshold: available RAM below 20% of total.
const DEFAULT_THRESHOLD_PERCENT: u8 = 20;

/// The default cgroup headroom threshold: available headroom below 20% of
/// the cgroup memory limit. Proposed policy parameter of the same rank as
/// `DEFAULT_THRESHOLD_PERCENT`; not ratified; the spec §5.1 table is not
/// amended.
pub const CGROUP_HEADROOM_THRESHOLD_PERCENT: u8 = 20;

/// The KV quantisation schemes the ladder may switch between.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantScheme {
    /// No quantisation.
    None,
    /// INT8 symmetric per head.
    Int8Sym,
    /// INT4 (coarser).
    Int4,
}

impl QuantScheme {
    /// The next coarser scheme, if any.
    pub fn coarser(self) -> Option<Self> {
        match self {
            QuantScheme::Int8Sym => Some(QuantScheme::Int4),
            QuantScheme::None | QuantScheme::Int4 => None,
        }
    }
}

/// A degradation request: the tunable knobs a request exposes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PressureRequest {
    /// The request the degradation belongs to.
    pub request_id: String,
    /// The pipeline phase the request is in.
    pub phase: String,
    /// Whether prefetch is currently enabled.
    pub prefetch: bool,
    /// Declared batch size, if any.
    pub batch_size: Option<u64>,
    /// Declared context length, if any.
    pub context_len: Option<u64>,
    /// Declared quantisation scheme, if any.
    pub quant: Option<QuantScheme>,
}

/// The outcome of one ladder step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Degradation {
    /// The ladder step that was taken (1 = D1 … 5 = D5).
    pub step: u8,
    /// A human-readable description of what changed.
    pub action: &'static str,
    /// The knobs that changed, named as they appear in the request.
    pub changed: Vec<&'static str>,
}

/// One cgroup memory view (v2 preferred, v1 fallback).
///
/// `max_bytes == None` means the literal `"max"` (the cgroup's way of
/// saying «no limit») — an absent source for pressure purposes, never
/// a reading of zero. `available_percent` mirrors the same rule: it is
/// `Some` only when a limit is published; otherwise `None`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CgroupPressure {
    /// Current usage in bytes.
    pub current_bytes: u64,
    /// The group's memory limit in bytes; `None` when unlimited (`"max"`)
    /// or when the limit file is unavailable on this host.
    pub max_bytes: Option<u64>,
    /// `memory.events` `high` (v2) or `0` (v1 — no equivalent counter).
    pub high_events: u64,
    /// `memory.events` `max` (v2) or the v1 `failcnt`.
    pub max_events: u64,
    /// `memory.events` `oom` (v2) or `0` (v1).
    pub oom_events: u64,
    /// `memory.events` `oom_kill` (v2) or `0` (v1).
    pub oom_kill_events: u64,
    /// Headroom `(max − current) * 100 / max`, only when a limit is
    /// published; otherwise `None`.
    pub available_percent: Option<u8>,
    /// `"cgroup-v2"` or `"cgroup-v1"` — where this view came from.
    pub source: &'static str,
}

/// One snapshot of the system-level figures. Every source is independently
/// present or absent — a missing source is `None`, never a fabricated
/// value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SystemFigures {
    /// `MemAvailable` in bytes; `None` when `/proc/meminfo` is unreadable.
    pub mem_available: Option<u64>,
    /// `MemTotal` in bytes; `None` when unreadable.
    pub mem_total: Option<u64>,
    /// The cgroup view (v2, else v1, else absent).
    pub cgroup: Option<CgroupPressure>,
    /// `VmRSS` in bytes; `None` when `/proc/self/status` is unreadable.
    pub vmrss_bytes: Option<u64>,
}

/// The result of a pressure probe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PressureStatus {
    /// Whether the system is under memory pressure (meminfo **or** cgroup
    /// headroom, per the thresholds; budget accounting is never merged in).
    pub pressured: bool,
    /// Available RAM as a percentage of total RAM; `0` when the meminfo
    /// figures are absent (never guessed).
    pub available_percent: u8,
    /// Bytes still available at the session budget level, if a ceiling is
    /// declared.
    pub budget_available: Option<u64>,
    /// The cgroup view, when the host publishes one.
    pub cgroup: Option<CgroupPressure>,
    /// Process-level resident set size, when readable.
    pub vmrss_bytes: Option<u64>,
}

/// The memory-pressure monitor.
///
/// Owns an `EventStream` so every degradation step is emitted as a
/// `nova.events/1` `budget_warning` event carrying `NOVA4014`.
#[derive(Debug)]
pub struct MemoryPressure<'a> {
    ledger: &'a mut Ledger,
    usage: BudgetPath,
    stream: EventStream,
    threshold_percent: u8,
    /// The ladder step last taken (0 = none, 5 = D5 exhausted).
    step: u8,
}

impl<'a> MemoryPressure<'a> {
    /// Creates a monitor over the shared budget accountant, charging budget
    /// conditions against `usage`, and emitting events on `stream`.
    pub fn new(
        ledger: &'a mut Ledger,
        usage: &BudgetPath,
        stream: EventStream,
    ) -> MemoryPressure<'a> {
        MemoryPressure {
            ledger,
            usage: usage.clone(),
            stream,
            threshold_percent: DEFAULT_THRESHOLD_PERCENT,
            step: 0,
        }
    }

    /// Sets the pressure threshold as a percentage of total RAM.
    pub fn with_threshold(mut self, percent: u8) -> Self {
        self.threshold_percent = percent;
        self
    }

    /// The ladder step last taken (0 = none, 5 = D5 exhausted).
    pub fn step(&self) -> u8 {
        self.step
    }

    /// The events emitted so far, oldest first.
    pub fn events(&self) -> impl Iterator<Item = &nova_events::Event> {
        self.stream.events()
    }

    /// Probes memory pressure from an observed `MemAvailable` and `MemTotal`
    /// (in bytes).
    ///
    /// Returns `pressured = true` when `available * 100 / total` is below the
    /// threshold. Also reports the session-level budget headroom from the
    /// shared ledger, kept separate from the system figure.
    ///
    /// This is the meminfo-only path — the pre-existing behaviour, byte for
    /// byte. Use [`Self::probe_live`] to additionally consult the live cgroup
    /// figures.
    pub fn probe(&mut self, mem_available: u64, mem_total: u64) -> PressureStatus {
        let figures = SystemFigures {
            mem_available: Some(mem_available),
            mem_total: Some(mem_total),
            cgroup: None,
            vmrss_bytes: None,
        };
        self.probe_full(&figures)
    }

    /// Like [`Self::probe`], but with the live cgroup figures (v2, else v1)
    /// and the process-level `VmRSS` folded in. On hosts publishing no
    /// cgroup limit (`"max"` or an unreadable layout) and no status file,
    /// the outcome is identical to [`Self::probe`].
    pub fn probe_live(&mut self, mem_available: u64, mem_total: u64) -> PressureStatus {
        let figures = SystemFigures {
            mem_available: Some(mem_available),
            mem_total: Some(mem_total),
            cgroup: gather_cgroup(),
            vmrss_bytes: nova_core::procfs::vmrss_bytes(),
        };
        self.probe_full(&figures)
    }

    /// One snapshot of every system-level figure. Never guesses: each source
    /// is present or `None` independently.
    ///
    /// * `mem_available`, `mem_total` — `/proc/meminfo` in bytes;
    /// * `cgroup` — cgroup v2 first, v1 fallback — `None` on both layouts' absence;
    /// * `vmrss_bytes` — `/proc/self/status` in bytes;
    pub fn read_system_figures(&self) -> SystemFigures {
        SystemFigures {
            mem_available: nova_core::procfs::meminfo_field_kb("MemAvailable")
                .map(|kb| kb.saturating_mul(1024)),
            mem_total: nova_core::procfs::meminfo_field_kb("MemTotal")
                .map(|kb| kb.saturating_mul(1024)),
            cgroup: gather_cgroup(),
            vmrss_bytes: nova_core::procfs::vmrss_bytes(),
        }
    }

    /// The full probe: meminfo (when both figures are present) plus cgroup
    /// (when a limited group is published). Each source contributes on its
    /// own; an absent source contributes nothing — it never fabricates a
    /// reading. The budget accountant's available session bytes are reported
    /// alongside, kept separate (`MEMORY_ENGINE_SPEC.md` §5.1).
    pub fn probe_full(&mut self, figures: &SystemFigures) -> PressureStatus {
        let available_percent = match (figures.mem_available, figures.mem_total) {
            (Some(available), Some(total)) => {
                if total == 0 {
                    0
                } else {
                    (available.saturating_mul(100) / total).min(100) as u8
                }
            }
            // Missing or unreadable meminfo: contribute 0 percent (never guessed).
            (Some(_), None) | (None, Some(_)) | (None, None) => 0,
        };
        let meminfo_pressured = match (figures.mem_available, figures.mem_total) {
            (Some(available), Some(total)) => {
                let percent = if total == 0 {
                    0
                } else {
                    (available.saturating_mul(100) / total).min(100) as u8
                };
                percent < self.threshold_percent
            }
            _ => false,
        };
        let cgroup_pressured = figures
            .cgroup
            .as_ref()
            .and_then(|c| c.available_percent)
            .map(|percent| percent < CGROUP_HEADROOM_THRESHOLD_PERCENT)
            .unwrap_or(false);
        let budget_available = self
            .ledger
            .available_at(BudgetLevel::Session);
        PressureStatus {
            pressured: meminfo_pressured || cgroup_pressured,
            available_percent,
            budget_available,
            cgroup: figures.cgroup.clone(),
            vmrss_bytes: figures.vmrss_bytes,
        }
    }

    /// Reads `MemAvailable` from `/proc/meminfo`, in bytes.
    ///
    /// Returns `None` when the file cannot be read or the field is absent.
    /// This is the production source; tests call [`Self::probe`] directly with
    /// controlled values so the behaviour is deterministic.
    pub fn read_mem_available() -> Option<u64> {
        nova_core::procfs::meminfo_field_kb("MemAvailable").map(|kb| kb * 1024)
    }

    /// Applies the next degradation-ladder step for `req`, emitting one
    /// `budget_warning` event (`NOVA4014`) per step taken.
    ///
    /// Steps are taken in order: D1 prefetch, D2 batch, D3 context, D4
    /// quantisation, then D5 refuses. When the ladder is exhausted the
    /// request is refused with `NOVA4001` (session path) or `NOVA4021`
    /// (operation path) **before** any allocation.
    pub fn degrade(
        &mut self,
        req: &PressureRequest,
    ) -> Result<Degradation, Diagnostic> {
        if self.step >= 5 {
            return self.refuse(req);
        }

        let next = self.step + 1;
        let degradation = match next {
            1 => self.step_d1(req)?,
            2 => self.step_d2(req)?,
            3 => self.step_d3(req)?,
            4 => self.step_d4(req)?,
            _ => return self.refuse(req),
        };
        self.step = next;
        self.emit_warning(&degradation, req)?;
        Ok(degradation)
    }

    /// Resets the ladder so a new request starts at D1.
    pub fn reset(&mut self) {
        self.step = 0;
    }

    // ---- ladder steps ---------------------------------------------------

    fn step_d1(&self, _req: &PressureRequest) -> Result<Degradation, Diagnostic> {
        Ok(Degradation {
            step: 1,
            action: "drop prefetch",
            changed: vec!["prefetch"],
        })
    }

    fn step_d2(&self, req: &PressureRequest) -> Result<Degradation, Diagnostic> {
        let changed = if req.batch_size.is_some() {
            vec!["batch_size"]
        } else {
            vec![]
        };
        Ok(Degradation {
            step: 2,
            action: "shrink batch",
            changed,
        })
    }

    fn step_d3(&self, req: &PressureRequest) -> Result<Degradation, Diagnostic> {
        let changed = if req.context_len.is_some() {
            vec!["context_len"]
        } else {
            vec![]
        };
        Ok(Degradation {
            step: 3,
            action: "reduce context",
            changed,
        })
    }

    fn step_d4(&self, req: &PressureRequest) -> Result<Degradation, Diagnostic> {
        let changed = if req.quant == Some(QuantScheme::Int8Sym) {
            vec!["quant"]
        } else {
            vec![]
        };
        Ok(Degradation {
            step: 4,
            action: "switch quantisation int8_sym -> int4",
            changed,
        })
    }

    // ---- refusal --------------------------------------------------------

    fn refuse(&self, req: &PressureRequest) -> Result<Degradation, Diagnostic> {
        let code = if self.usage.contains(BudgetLevel::Operation) {
            "NOVA4021"
        } else {
            "NOVA4001"
        };
        Err(Diagnostic::new(
            code,
            format!(
                "degradation ladder exhausted for request {} in phase {}: refusing work",
                req.request_id, req.phase
            )
        )
        .with_path(format!("memory_pressure.request.{}", req.request_id))
        .with_hint("Reduce the workload or request a larger session budget.".to_owned()))
    }

    // ---- event emission -------------------------------------------------

    fn emit_warning(
        &mut self,
        degradation: &Degradation,
        req: &PressureRequest,
    ) -> Result<(), Diagnostic> {
        let detail = nova_canonical::Value::object([
            ("step".to_owned(), nova_canonical::Value::Int(degradation.step as i64)),
            (
                "action".to_owned(),
                nova_canonical::Value::string(degradation.action),
            ),
            (
                "changed".to_owned(),
                nova_canonical::Value::Array(
                    degradation
                        .changed
                        .iter()
                        .map(|s| nova_canonical::Value::string(*s))
                        .collect(),
                ),
            ),
        ]);
        self.stream.emit(
            EventSpec::kind(EventKind::BudgetWarning)
                .request(&req.request_id)
                .phase(&req.phase)
                .code(MEMORY_PRESSURE)
                .message(format!(
                    "memory pressure degradation step {}: {}",
                    degradation.step, degradation.action
                ))
                .detail(detail),
        );
        Ok(())
    }
}

/// One headroom figure: `(max − current) * 100 / max`, clamped to 100;
/// `0` when `max` is `0` (mirroring the meminfo zero-total behaviour).
fn headroom_percent(current: u64, max: u64) -> u8 {
    if max == 0 {
        return 0;
    }
    (max.saturating_sub(current).saturating_mul(100) / max).min(100) as u8
}

/// Gathers the cgroup view: v2 first, v1 fallback, absent otherwise.
///
/// `memory.max` of `"max"` (no limit) contributes `max_bytes: None` — an
/// absent source, never a reading of zero. `memory.events` is used when
/// present; otherwise counters default to `0` (refused, never guessed).
fn gather_cgroup() -> Option<CgroupPressure> {
    if let Some(current) = nova_core::cgroup::memory_current() {
        let max_bytes = nova_core::cgroup::memory_max();
        let events = nova_core::cgroup::memory_events().unwrap_or(nova_core::MemoryEvents {
            high: 0,
            max: 0,
            oom: 0,
            oom_kill: 0,
        });
        return Some(CgroupPressure {
            current_bytes: current,
            max_bytes,
            high_events: events.high,
            max_events: events.max,
            oom_events: events.oom,
            oom_kill_events: events.oom_kill,
            available_percent: max_bytes.map(|limit| headroom_percent(current, limit)),
            source: "cgroup-v2",
        });
    }
    // cgroup v1 fallback. v1 has no split "high"/"max" events; `failcnt`
    // counts allocation refusals, recorded as `max_events`.
    let current = nova_core::cgroup::v1_usage()?;
    let max_bytes = nova_core::cgroup::v1_limit();
    let failcnt = nova_core::cgroup::v1_failcnt().unwrap_or(0);
    Some(CgroupPressure {
        current_bytes: current,
        max_bytes,
        high_events: 0,
        max_events: failcnt,
        oom_events: 0,
        oom_kill_events: 0,
        available_percent: max_bytes.map(|limit| headroom_percent(current, limit)),
        source: "cgroup-v1",
    })
}

impl<'a> Drop for MemoryPressure<'a> {
    fn drop(&mut self) {
        // Nothing to release: the monitor holds no reservations and no
        // memory. The budget accountant owns the accounting.
        let _ = self;
    }
}
