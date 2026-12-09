# ADR-0011 — Numeric success criteria per phase

| Field | Value |
|---|---|
| **ID** | ADR-0011 |
| **Status** | **Approved — project lead, 2026-11-14** (numeric thresholds of ROADMAP.md §5 ratified; the principle was already ratified 2026-11-12/13) |
| **Date** | 2026-11-13 |
| **Deciders** | Project lead (ratification) · Architecture agent (draft) |
| **Approval evidence** | Ratified by the project lead, session of 2026-11-13, by transcription of the session brief (see decisions/README.md §Change log). Ratified part: the principle — no capability claim without a reproducible benchmark (first ratified 2026-11-12 as part of the founding brief). The numeric thresholds are attached to the roadmap and remain Proposed; no value in `ROADMAP.md` §5 is approved by this ADR. <br>Follow-up ruling 2026-11-14: the numeric thresholds of ROADMAP.md §5 are **Approved**. A number becomes a capability only through a recorded measurement (ADR-0011 §4); ratification binds the gate, not the result. |
| **Scope** | Every phase must carry measurable numeric gates; research targets are never reported as achieved capabilities. |
| **Related** | ADR-0012, ADR-0016, ADR-0011 companions · `PROJECT_SPEC.md` §6–§7 · `ROADMAP.md` · `BENCHMARK_PLAN.md` · `STATE.md` |

## 1. Context

Phase 0 of NOVA AI is a documentation-only phase. It produces specifications, architectural
decisions and requirements, but no executable code, no benchmark harness run and no measured
result. This creates a specific governance hazard: the documents produced in Phase 0 are full
of numbers, and any reader who does not distinguish a *proposed threshold* from an *achieved
measurement* will misread the project's maturity.

The founding brief established the governing principle: the project is judged by measured
evidence, not by design intent, and no performance or capability claim may be recorded as
achieved without a reproducible benchmark. That principle, however, was ratified as a
*principle*. It did not by itself establish *where* numeric thresholds live, *which* metrics
each phase must gate on, or *how* a threshold differs from a target. Phase 1 implementation
work would otherwise begin with an ambiguous gate set — either an empty one (nothing measurable
to satisfy) or an accidental one (thresholds invented ad hoc by whoever writes the code).

Two classes of numeric statement must be kept strictly apart:

* **Success criteria / gates** — numbers a phase must meet for that phase to be declared
  complete.
* **Research targets** — ambitious numbers that describe a direction of travel. `PROJECT_SPEC.md`
  §7.1 lists, among others, running a 1B-parameter INT4 model on a 4 GB device with a defined
  context length (`R-1B-4GB`) and training a small model from scratch entirely within 4 GB RAM
  (`R-TRAIN-4GB`). Both are labelled *Target — unproven*.

This ADR fixes the policy for Phase 0 and defines the mechanism by which the numeric parts of
the project can later be made binding.

## 2. Decision

1. **Every phase carries a measurable numeric gate set.** A phase is not complete, and no
   phase exit is signed off, without a set of numeric gates that is written down before the
   phase begins and is evaluated against artefacts afterwards.

2. **The gate set must cover, at minimum, the following metric families** (a phase may add
   more; it may not drop these without a superseding ADR):

   | Metric family | Example of what is measured |
   |---|---|
   | Latency | TTFT, per-request latency, safepoint responsiveness |
   | Peak resident memory | peak RSS of a workload, budget headroom |
   | Throughput | decode tok/s, prefill tok/s, GEMM GFLOPS, steps/s |
   | Compile time | front-end lines/s, end-to-end build time per module |
   | Allocation counts | allocation count, bytes allocated, peak, reuse ratio |
   | Tolerance bounds | maximum permitted deviation of a kernel or optimiser pass from its reference |

3. **The numbers themselves live in `ROADMAP.md`.** Phase gates are specified there, per phase,
   as a table of metric / target value / hardware profile / measurement procedure. Every numeric
   threshold in `ROADMAP.md` is labelled **Proposed** until the project lead ratifies it, at
   which point it may be relabelled **Approved**. A proposed threshold is a planning artefact;
   it is not a commitment, not a promise to the public, and not a result.

4. **A number becomes a capability only through a recorded measurement.** To be reported as
   achieved, a value must be accompanied by a benchmark run id under `bench/results/`, and the
   result record must include the hardware profile (`HP-LEGACY`, `HP-SKY`, `HP-MODERN`,
   `HP-ARM`, `HP-TINY`), toolchain versions, seeds, git revision and the exact command line
   used to produce it, as required by `PROJECT_SPEC.md` §6 (N7).

5. **Research targets are explicitly labelled and never reported as achieved.** The targets
   `R-1B-4GB` (1B-parameter INT4 inference on a 4 GB device) and `R-TRAIN-4GB` (training a
   small model from scratch within 4 GB) remain, at all times, research targets. They may be
   discussed, pursued and partially approached, but in NOVA AI documents, README material,
   status reports and user-facing text they must never be presented as achieved capabilities,
   and no text may state or imply that such a target has been reached.

6. **Phase 0 contains no achievement claims.** Because Phase 0 produces no executable code and
   no benchmark results, no document produced in Phase 0 may state or imply that any capability,
   benchmark, throughput or memory bound has been demonstrated. Phase 0 documents describe
   intent, requirements and proposed gates only.

7. **Where a metric family cannot yet be measured, it is recorded as unmeasurable in this phase
   rather than approximated.** An honest "not yet measurable" is a valid gate outcome; an
   invented number is not.

## 3. Alternatives considered

| Alternative | Why rejected |
|---|---|
| Qualitative gates ("it works", "performs acceptably") | Unfalsifiable. A gate that cannot fail provides no steering signal during development and cannot be checked by a reviewer or an agent. |
| Fixing numeric thresholds only at the end of the project | Zero steering value during implementation. Gates discovered after the work is done cannot redirect the work, and the project would accumulate unmeasured engineering decisions. |
| Per-component metrics with no phase-level gate set | Individual optimisations can each look healthy while the system as a whole misses its objective (the classic case: fast kernels inside an allocation-heavy runtime). Phase-level gates are the only level that reflects user-visible outcome. |
| Reporting research targets as near-achieved to create momentum | Directly violates the evidence principle and destroys the only objective signal the project has. A target reported as achieved is worse than no target at all. |
| Publishing only the final target numbers and hiding intermediate ones | Hides the actual trajectory, prevents regression detection, and makes the numbers unfalsifiable after the fact. |

## 4. Rationale

The whole value proposition of NOVA AI — running models locally on weak hardware, training on
small devices, owning the core stack — is an empirical claim about memory, latency and
throughput on specific hardware profiles. Such claims cannot be settled by design review.
They can only be settled by measurement, and only if the threshold to be measured was written
down beforehand. Otherwise the threshold is chosen after seeing the result, which converts a
benchmark into a demonstration.

Fixing the *structure* of the gate set now (which metric families must be covered, where the
numbers live, how they get ratified, what evidence converts a number into a claim) is the
largest useful decision available in a documentation-only phase. It costs no implementation
effort, forecloses the most damaging failure mode (unfalsifiable self-assessment), and keeps
Phase 1 from having to invent a measurement culture while it is busy writing a lexer.

The separation of "proposed threshold" from "achieved capability" is deliberately blunt. The
project will be under pressure to say that a 4 GB device can host a 1B-parameter model, because
that sentence is attractive. The label `Target — unproven` and the rule in §2.5 exist
specifically to make that sentence unavailable without a run id.

Ratified status is *partial* because the principle is settled while the numbers are not. The
project lead has ratified the principle; the individual thresholds in `ROADMAP.md` remain
Proposed until ratified under the same mechanism, and this ADR does not pre-approve any
particular value.

## 5. Consequences

### 5.1 Positive

* Phase exits become objectively decidable: a reviewer can check a phase against a written
  threshold and a result artefact rather than against an opinion.
* Regression detection becomes possible: a gate set recorded per phase allows later phases to
  be compared against the previous baseline, which is how the "no optimisation pass without a
  before/after benchmark" rule in `PROJECT_SPEC.md` §7.2 is enforced.
* The document set remains honest: Proposed thresholds and unproven targets are clearly
  distinguishable from results, which protects the project's credibility when external readers
  evaluate it.
* Agents can consume the gates: numeric gates expressed in a machine-readable table are
  directly checkable by an automated review process.
* Research directions such as 1B-parameter INT4 inference on a 4 GB device and from-scratch
  training within 4 GB remain visible as goals without being mistaken for results.

### 5.2 Costs and negative effects

* Every phase requires measurement infrastructure (harness, baselines, result archiving) before
  its exit can be evaluated, which consumes a non-trivial share of early-phase effort.
* Numeric gates that are set too early tend to be wrong: the first implementation is often
  several times off any reasonable guess, and a badly chosen gate produces churn and
  demoralisation rather than discipline.
* Writing a gate set forces decisions about hardware profiles and workload definitions that
  would otherwise have been deferred, and these decisions can be wrong.
* Threshold proposals that remain unratified create a class of "pending" documentation state
  that must be tracked (`STATE.md`) to avoid being read as commitments.
* Restricting the language of claims reduces rhetorical freedom in README and status
  reporting, and a project that is early and pre-ratified will appear less impressive than a
  project that overstates.

### 5.3 Risks and mitigations

| Risk | Mitigation |
|---|---|
| A proposed threshold is quoted externally as an achieved result. | Every numeric row carries an explicit state label (`Proposed`, `Approved`, `Measured`), and every measured value requires a run id before it may be described as achieved. |
| Gates are chosen to be trivially passable. | Gate sets are ratified by the project lead, not authored solely by the implementing agent; ratification is recorded in the ADR trail. |
| A threshold is technically unreachable and the phase stalls. | A threshold that proves structurally wrong is re-rated by a new ADR rather than silently ignored; the recorded failure is itself a useful artefact. |
| Measurement noise is mistaken for a real change. | `BENCHMARK_PLAN.md` defines the statistical method and the repetition policy; every result records the profile, seeds, toolchain versions and command line so that comparisons are reproducible. |
| The research targets are gradually hardened into claims through repetition. | `R-1B-4GB` and `R-TRAIN-4GB` keep their "Target — unproven" label in `PROJECT_SPEC.md` §7.1, and any promotion requires a recorded benchmark plus a superseding ADR. |
| A phase has no measurable gate because the metric family does not yet exist in the harness. | The phase records the metric as "not yet measurable" with the planned harness capability; that is a valid, honest gate outcome. |

## 6. Compliance check

Verification is performed by inspection of the document set and by the benchmark archive, using
the following concrete checks (each is a procedure to be executed, not a recorded outcome):

1. **Gate coverage.** In `ROADMAP.md`, confirm that every phase entry has a gate table whose
   rows collectively cover the metric families of §2.2 (latency, peak RSS, throughput, compile
   time, allocation counts, tolerance bounds), or an explicit "not yet measurable" note.
   Procedure: `grep -nE "Proposed|Approved|Measured" ROADMAP.md`.
2. **Threshold labelling.** Confirm that no numeric threshold in `ROADMAP.md` is presented
   without a state label, and that no threshold is labelled `Approved` without a ratification
   reference. Procedure: `grep -n "Proposed" ROADMAP.md`.
3. **Research-target labelling.** Confirm that `PROJECT_SPEC.md` §7.1 still labels `R-1B-4GB`
   and `R-TRAIN-4GB` as targets and not as capabilities.
   Procedure: `grep -nE "R-1B-4GB|R-TRAIN-4GB|Target — unproven" PROJECT_SPEC.md`.
4. **No achievement language in Phase 0 artefacts.** Scan the specification set and this ADR
   directory for phrasing that asserts a reached target.
   Procedure: `grep -rniE "achieved|already runs|proven to|as fast as|reaches [0-9]+ " --include="*.md" .`
   and check every hit against the definition in §2.4.
5. **Evidence for any measured claim.** For each value described as measured, confirm a
   corresponding run id exists in the benchmark archive.
   Procedure: `ls bench/results/` and cross-reference the run id quoted in the document.
6. **Future automated check.** A future phase-gate test suite (working name
   `tests/bench/gates.rs`) is expected to assert that each phase gate in `ROADMAP.md` has a
   matching recorded result entry, and that no gate row lacks a metric family.

## 7. Status notes

* **Ratified (partial).** The principle — no capability claim without a reproducible benchmark —
  is ratified by the project lead (2026-11-12). The mechanism above (gate families, the
  `ROADMAP.md` location, the Proposed→Approved→Measured labelling, the research-target rule)
  is proposed under the ratified principle.
* **Numeric thresholds remain Proposed.** No value in `ROADMAP.md` is approved by this ADR. Each
  requires the same ratification the principle received, recorded against the relevant ADR.
* **Phase 0 effect.** Nothing in this ADR asserts, implies or forecasts that any threshold is
  met. The current phase produces documentation only; no benchmark exists to reference.
* **Research targets.** `R-1B-4GB` and `R-TRAIN-4GB` are recorded as research targets with a
  defined context length / steps-per-second / convergence-curve reporting shape. Progress
  toward them may be reported as progress; it may not be reported as attainment.
* **Follow-up.** When the first phase gate set is ratified, this ADR should be revisited to
  either move to `Approved (معتمد بالكامل)` or to record the specific labels and thresholds
  that were adopted, and to state whether any gate family had to be amended.
* **Interaction with the pivot.** ADR-0012 changes what NOVA AI *is*, not how it is measured;
  the evidence policy continues to apply to the agent interface, the runtime and the engines
  on the same terms.
