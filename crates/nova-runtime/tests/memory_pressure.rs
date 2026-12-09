//! Tests for memory-pressure management and the degradation ladder
//! (`MEMORY_ENGINE_SPEC.md` §5).
//!
//! These tests drive `MemoryPressure` with controlled memory values and a
//! deterministic `LogicalClock`, asserting that pressure is detected, the
//! ladder is walked in order, and every step emits a `nova.events/1`
//! `budget_warning` event carrying `NOVA4014`. No engine, no kernel, no real
//! model is involved.

use nova_budget::{BudgetLevel, BudgetPath, Ledger, ResourceEnvelope};
use nova_events::{EventKind, EventStream, LogicalClock};
use nova_runtime::memory_pressure::{
    Degradation, MemoryPressure, PressureRequest, QuantScheme, MEMORY_PRESSURE,
};

const MIB: u64 = 1024 * 1024;

fn usage() -> BudgetPath {
    BudgetPath::of([BudgetLevel::Process, BudgetLevel::Session])
}

fn stream() -> EventStream {
    EventStream::with_clock("test-session", Box::new(LogicalClock::new()))
}

fn request() -> PressureRequest {
    PressureRequest {
        request_id: "req-1".to_owned(),
        phase: "inference".to_owned(),
        prefetch: true,
        batch_size: Some(32),
        context_len: Some(1024),
        quant: Some(QuantScheme::Int8Sym),
    }
}

fn event_messages(mp: &MemoryPressure) -> Vec<(EventKind, Option<&'static str>, Option<String>)> {
    mp.events()
        .map(|e| (e.kind, e.code, e.message.clone()))
        .collect()
}

#[test]
fn pressure_is_detected_when_available_ram_drops_below_threshold() {
    let mut ledger = Ledger::new();
    let mut mp = MemoryPressure::new(&mut ledger, &usage(), stream());

    // 1 GiB available of 5 GiB total = 20%, exactly at the default
    // threshold: not pressured (strictly below is required).
    let status = mp.probe(1 * MIB * 1024, 5 * MIB * 1024);
    assert_eq!(status.available_percent, 20);
    assert!(!status.pressured);

    // 512 MiB of 5 GiB = 10%: pressured.
    let status = mp.probe(512 * MIB, 5 * MIB * 1024);
    assert_eq!(status.available_percent, 10);
    assert!(status.pressured);
}

#[test]
fn pressure_threshold_is_configurable() {
    let mut ledger = Ledger::new();
    let mut mp = MemoryPressure::new(&mut ledger, &usage(), stream()).with_threshold(50);

    // 30% of total: below a 50% threshold => pressured.
    let status = mp.probe(3 * MIB * 1024, 10 * MIB * 1024);
    assert_eq!(status.available_percent, 30);
    assert!(status.pressured);
}

#[test]
fn degradation_ladder_is_applied_in_order() {
    let mut ledger = Ledger::new();
    let mut mp = MemoryPressure::new(&mut ledger, &usage(), stream());
    let req = request();

    let expected: &[(u8, &'static str, &[&str])] = &[
        (1, "drop prefetch", &["prefetch"]),
        (2, "shrink batch", &["batch_size"]),
        (3, "reduce context", &["context_len"]),
        (4, "switch quantisation int8_sym -> int4", &["quant"]),
    ];
    for (step, action, changed) in expected {
        let deg = mp.degrade(&req).unwrap();
        assert_eq!(deg.step, *step, "expected ladder step {step}");
        assert_eq!(deg.action, *action);
        assert_eq!(deg.changed, *changed);
    }

    // The ladder is now exhausted: the next call refuses before allocation.
    let err = mp.degrade(&req).unwrap_err();
    assert_eq!(err.code, "NOVA4001");
    // D1..D4 were taken; the refusal (D5) does not itself increment the step.
    assert_eq!(mp.step(), 4);
}

#[test]
fn every_degradation_emits_a_budget_warning_event_with_nova4014() {
    let mut ledger = Ledger::new();
    let mut mp = MemoryPressure::new(&mut ledger, &usage(), stream());
    let req = request();

    for _ in 0..4 {
        mp.degrade(&req).unwrap();
    }

    let events = event_messages(&mp);
    assert_eq!(events.len(), 4, "exactly one event per ladder step");
    for (kind, code, message) in &events {
        assert_eq!(*kind, EventKind::BudgetWarning);
        assert_eq!(*code, Some(MEMORY_PRESSURE));
        assert!(message.is_some(), "every step carries a message");
    }
    // Events are ordered D1..D4 as they were taken.
    let msgs: Vec<&str> = events
        .iter()
        .map(|(_, _, m)| m.as_deref().unwrap_or(""))
        .collect();
    assert!(msgs[0].contains("step 1"));
    assert!(msgs[1].contains("step 2"));
    assert!(msgs[2].contains("step 3"));
    assert!(msgs[3].contains("step 4"));
}

#[test]
fn the_same_request_produces_the_same_events_deterministically() {
    fn run() -> (
        Vec<Degradation>,
        Vec<(EventKind, Option<&'static str>, Option<String>)>,
    ) {
        let mut ledger = Ledger::new();
        let mut mp = MemoryPressure::new(&mut ledger, &usage(), stream());
        let req = request();
        let mut degs = Vec::new();
        for _ in 0..4 {
            degs.push(mp.degrade(&req).unwrap());
        }
        (degs, event_messages(&mp))
    }

    let (degs1, events1) = run();
    let (degs2, events2) = run();
    assert_eq!(degs1, degs2);
    assert_eq!(events1, events2);
}

#[test]
fn a_fresh_monitor_has_emitted_no_events() {
    let mut ledger = Ledger::new();
    let mp = MemoryPressure::new(&mut ledger, &usage(), stream());
    assert_eq!(mp.step(), 0);
    assert!(mp.events().next().is_none());
}

#[test]
fn budget_headroom_is_reported_alongside_system_pressure() {
    let mut envelope = ResourceEnvelope::new();
    envelope = envelope.with_limit(BudgetLevel::Session, 16 * MIB);
    let ledger = Ledger::with_envelope(&envelope);
    let mut ledger = ledger; // mutable binding for the monitor
    let mut mp = MemoryPressure::new(&mut ledger, &usage(), stream());
    let status = mp.probe(100 * MIB, 1 * MIB * 1024);
    // Session ceiling is 16 MiB, nothing reserved yet => full headroom.
    assert_eq!(status.budget_available, Some(16 * MIB));
}

// ---------- Phase 4 re-audit: detection sources (cgroup v2/v1, VmRSS) ----------

fn system_figures(
    mem_available: Option<u64>,
    mem_total: Option<u64>,
    cgroup: Option<nova_runtime::memory_pressure::CgroupPressure>,
    vmrss_bytes: Option<u64>,
) -> nova_runtime::memory_pressure::SystemFigures {
    use nova_runtime::memory_pressure::SystemFigures;
    SystemFigures { mem_available, mem_total, cgroup, vmrss_bytes }
}

fn cgroup_v2(current: u64, max: Option<u64>) -> nova_runtime::memory_pressure::CgroupPressure {
    use nova_runtime::memory_pressure::CgroupPressure;
    let available_percent = max.map(|limit| {
        if limit == 0 { 0 } else { ((limit.saturating_sub(current)).saturating_mul(100) / limit).min(100) as u8 }
    });
    CgroupPressure {
        current_bytes: current,
        max_bytes: max,
        high_events: 3,
        max_events: 7,
        oom_events: 1,
        oom_kill_events: 0,
        available_percent,
        source: "cgroup-v2",
    }
}

#[test]
fn cgroup_v2_limited_group_with_low_headroom_contributes_pressure() {
    let mut ledger = Ledger::new();
    let mut mp = MemoryPressure::new(&mut ledger, &usage(), stream());
    // meminfo calm: 50% of 10 GiB available.
    let status = mp.probe_full(&system_figures(Some(5 * MIB * 1024), Some(10 * MIB * 1024), Some(cgroup_v2(9 * MIB * 1024, Some(10 * MIB * 1024))), None));
    // 10% headroom — below the 20% cgroup headroom threshold.
    assert!(status.pressured, "cgroup headroom pressure must register even when meminfo is calm");
    assert_eq!(status.available_percent, 50);
    assert_eq!(status.cgroup.as_ref().unwrap().source, "cgroup-v2");
    assert_eq!(status.cgroup.as_ref().unwrap().available_percent, Some(10));
}

#[test]
fn cgroup_max_literal_contributes_nothing() {
    let mut ledger = Ledger::new();
    let mut mp = MemoryPressure::new(&mut ledger, &usage(), stream());
    // Unlimited group ("max"): no pressure contribution, regardless of usage.
    let status = mp.probe_full(&system_figures(Some(9 * MIB * 1024), Some(10 * MIB * 1024), Some(cgroup_v2(9 * MIB * 1024, None)), None));
    assert_eq!(status.available_percent, 90);
    assert!(!status.pressured);
    assert_eq!(status.cgroup.as_ref().unwrap().max_bytes, None);
    assert_eq!(status.cgroup.as_ref().unwrap().available_percent, None);
}

#[test]
fn cgroup_absent_and_meminfo_absent_never_pressure() {
    let mut ledger = Ledger::new();
    let mut mp = MemoryPressure::new(&mut ledger, &usage(), stream());
    // No cgroup, no meminfo figures: nothing to pressure from.
    let status = mp.probe_full(&system_figures(None, None, None, None));
    assert!(!status.pressured);
    assert_eq!(status.available_percent, 0);
    // meminfo only: vmrss reported but no cgroup anywhere.
    let status = mp.probe_full(&system_figures(Some(1 * MIB * 1024), Some(2 * MIB * 1024), None, Some(123 * MIB)));
    assert_eq!(status.available_percent, 50);
    assert_eq!(status.vmrss_bytes, Some(123 * MIB));
    assert_eq!(status.cgroup, None);
}

#[test]
fn meminfo_only_path_is_identical_to_the_existing_probe() {
    let mut ledger_a = Ledger::new();
    let mut ledger_b = Ledger::new();
    let mut mp_a = MemoryPressure::new(&mut ledger_a, &usage(), stream());
    let mut mp_b = MemoryPressure::new(&mut ledger_b, &usage(), stream());
    let via_probe = mp_a.probe(512 * MIB, 5 * MIB * 1024);
    let via_figures = mp_b.probe_full(&system_figures(Some(512 * MIB), Some(5 * MIB * 1024), None, None));
    // Same pressured/percent/budget fields — availability may carry no cgroup.
    assert_eq!(via_probe.pressured, via_figures.pressured);
    assert_eq!(via_probe.available_percent, via_figures.available_percent);
    assert_eq!(via_probe.budget_available, via_figures.budget_available);
    assert_eq!(via_figures.cgroup, None);
}

#[test]
fn headroom_saturates_when_current_exceeds_max() {
    let mut ledger = Ledger::new();
    let mut mp = MemoryPressure::new(&mut ledger, &usage(), stream());
    // current > max: headroom saturates at zero ⇒ pressure.
    let status = mp.probe_full(&system_figures(Some(9 * MIB * 1024), Some(10 * MIB * 1024), Some(cgroup_v2(11 * MIB * 1024, Some(10 * MIB * 1024))), None));
    assert!(status.pressured);
    assert_eq!(status.cgroup.as_ref().unwrap().available_percent, Some(0));
    // max == 0 mirrors the zero-total behaviour: headroom 0 ⇒ pressured.
    let status = mp.probe_full(&system_figures(Some(1 * MIB * 1024), Some(10 * MIB * 1024), Some(cgroup_v2(0, Some(0))), None));
    assert!(status.pressured);
    assert_eq!(status.cgroup.as_ref().unwrap().available_percent, Some(0));
}

#[test]
fn cgroup_v1_fallback_reports_failcnt_as_max_events() {
    let mut ledger = Ledger::new();
    let mut mp = MemoryPressure::new(&mut ledger, &usage(), stream());
    use nova_runtime::memory_pressure::CgroupPressure;
    let cgroup = CgroupPressure {
        current_bytes: 8 * MIB * 1024,
        max_bytes: Some(10 * MIB * 1024),
        high_events: 0,
        max_events: 4,
        oom_events: 0,
        oom_kill_events: 0,
        available_percent: Some(20), // exactly at the threshold → not pressured
        source: "cgroup-v1",
    };
    let status = mp.probe_full(&system_figures(Some(5 * MIB * 1024), Some(10 * MIB * 1024), Some(cgroup), None));
    assert_eq!(status.cgroup.as_ref().unwrap().source, "cgroup-v1");
    assert_eq!(status.cgroup.as_ref().unwrap().max_events, 4);
    assert_eq!(status.available_percent, 50);
    assert!(!status.pressured);
}

#[test]
fn vmrss_flows_into_the_status() {
    let mut ledger = Ledger::new();
    let mut mp = MemoryPressure::new(&mut ledger, &usage(), stream());
    let status = mp.probe_full(&system_figures(None, None, None, Some(97 * MIB)));
    assert_eq!(status.vmrss_bytes, Some(97 * MIB));
    assert!(!status.pressured);
}

#[test]
fn read_system_figures_does_not_collapse_on_this_host() {
    let mut ledger = Ledger::new();
    let mp = MemoryPressure::new(&mut ledger, &usage(), stream());
    let figures = mp.read_system_figures();
    // No assertion about which sources are present — the host decides;
    // this call must simply not panic and return a coherent struct.
    if let (Some(available), Some(total)) = (figures.mem_available, figures.mem_total) {
        assert!(available > 0);
        assert!(total >= available);
    }
    if let Some(cgroup) = &figures.cgroup {
        assert!(matches!(cgroup.source, "cgroup-v2" | "cgroup-v1"));
    }
    let _ = figures.vmrss_bytes;
}
