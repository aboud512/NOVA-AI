# ADR-0018 — Agent session model: isolation, resource limits, cancellation

| Field | Value |
|---|---|
| **ID** | ADR-0018 |
| **Status** | Approved (معتمد بالكامل) |
| **Date** | 2026-11-13 |
| **Deciders** | Project lead (ratification) · Architecture agent (draft) |
| **Approval evidence** | Ratified by the project lead, session of 2026-11-13, by transcription of the session brief (see decisions/README.md §Change log). |
| **Scope** | Proposal for how agent sessions are identified, isolated, budgeted and cancelled. |
| **Related** | ADR-0013, ADR-0015, ADR-0019, ADR-0024 · `SECURITY_MODEL.md` · `RUNTIME_SPEC.md` · `MEMORY_ENGINE_SPEC.md` |

## 1. Context

The NOVA Agent Interface (ADR-0015) is the primary surface of NOVA AI, and a session is the
unit in which an agent's work happens. Because the interface is now the product's main entry
point, the session is no longer an internal detail of a compiler driver: it is where a foreign
consumer's code meets the system's resources.

Several properties of the session model are already established by other decisions and are not
open:

* The runtime treats memory as a budget, not a heap (`ARCHITECTURE.md` §1, A4): allocation is
  charged to a budget, and the runtime refuses work it cannot afford rather than dying from
  out-of-memory.
* Effects are statically declared and enforced at runtime against a capability manifest
  (A3); capability grants and revocation are part of the public interface (ADR-0015).
* Cancellation is cooperative and takes effect at safepoints (`PROJECT_SPEC.md` §5.3, R3), and
  the IR carries safepoints for exactly this purpose (ADR-0019).
* Isolation is a security control, and process-level isolation is reserved for untrusted
  workloads (`ARCHITECTURE.md` §8, `SECURITY_MODEL.md` §4).

What is *not* yet decided is the composition of these into a per-session model: what a
session is, what it owns, what it is allowed to spend, how sessions relate to one another, and
what happens at teardown. This ADR proposes that composition. It is a **proposal**: the
specific numbers — budget defaults, thread allowances, wall-clock limits — are deliberately left
as parameters to be calibrated against measurement under ADR-0011, not asserted here.

## 2. Decision (proposal)

### 2.1 Session identity and state

1. **Every session has a stable identity.** A session is created with a session identifier
   (`nova.session/1`) and carries: its identity, its granted capability set, its memory budget,
   its thread allowance, its wall-clock budget, and its cancellation token. These are
   readable through the interface at any time.

2. **Sessions are created explicitly.** There is no implicit ambient session. The process
   starts with no session and no budget; an agent must create a session, and what it may then
   do is bounded by that session.

3. **Session state is inspectable.** The interface exposes the session's current grants,
   budget consumption, running work and cancellation state, so an agent can reason about its
   own position rather than discovering it by failure.

### 2.2 Isolation

4. **Sessions are isolated from one another:**
   * **Separate arenas.** Each session allocates from its own arena hierarchy; a session's
     allocations are not visible in another session's arena.
   * **Separate capability grants.** A grant given to one session is not inherited by another;
     grants are not transitive across sessions.
   * **No implicit shared mutable state.** Shared objects must be explicitly created as shared
     and explicitly permitted; there is no ambient global mutable state between sessions.

5. **Isolation is in-process by default.** Sessions are separated by arenas, capability sets
   and budgets, not by address spaces. Process-level isolation is reserved for untrusted
   workloads, where the Security Model requires it.

6. **The compiler and the engine layers are trusted and shared.** The isolation boundary is
   between *sessions*, not between the system's own components. A session cannot corrupt the
   runtime, but a runtime defect can affect all sessions.

### 2.3 Resource limits

7. **Each session carries four limits**, each explicitly granted at creation and adjustable
   only by an explicit grant operation:

   | Limit | Meaning | Enforcement point |
   |---|---|---|
   | Memory budget | Maximum bytes the session may hold resident, across all arenas it owns. | Allocation time, with pre-flight reservation. |
   | Thread allowance | Maximum number of threads the session may occupy concurrently, from the runtime thread pool. | Thread creation / task admission. |
   | Wall-clock budget | Maximum elapsed time the session may consume across its admitted work. | Checked at safepoints and at admission points. |
   | Cancellation token | The session's handle for cooperative cancellation of its own work or of individual requests. | Safepoints; region boundaries; bounded loops. |

8. **A session cannot exceed its budget.** Exceeding a budget yields a **structured
   `OutOfBudget` error** — with the requested amount, the available amount, the limit and the
   limit's kind — not an out-of-memory kill and not an abrupt process abort. The error
   propagates to the affected request and leaves the session alive and usable.

9. **Budget exhaustion is distinguished from cancellation.** A budget error means the work was
   refused for cost reasons and may be retried with a smaller request or a larger grant; a
   cancellation means the work was deliberately stopped. The two are separate outcomes with
   separate codes.

10. **Budget accounting is observable.** The interface reports consumption against each limit,
    so an agent can size its own requests before submitting them. This is the same
    observability that `PROJECT_SPEC.md` §5.3 (R6) requires of the runtime's profiling
    counters.

### 2.4 Cancellation

11. **Long-running work is cancellable at safepoints.** Safepoints occur at region boundaries
    and inside bounded loops — that is, at the points the IR marks as safe to interrupt
    (ADR-0019). Cancellation is cooperative: a request that is cancelled stops at its next
    safepoint.

12. **Cancellation is immediate in effect, delayed in time.** A cancellation issued by the
    agent takes effect at the target's next safepoint; the interface must report the target's
    cancellation state so the agent can distinguish "cancelled and stopped" from "cancellation
    requested, still running to its next safepoint".

13. **Cancellation releases resources as it unwinds.** A cancelled request releases the
    resources it held, within the same accounting model as normal completion.

14. **Cancellation is not an error condition for the session.** A cancelled request returns a
    cancellation result, not a failure. The session remains usable, with whatever budget it has
    left.

### 2.5 Teardown

15. **Teardown is deterministic and complete.** Session teardown releases every resource the
    session holds: arenas, pooled buffers, thread-pool slots, in-flight handle state, and any
    reserved-but-unused budget. It is not a garbage-collection event.

16. **Teardown reports what was released.** The teardown result enumerates the resources
    released and the budget returned to the pool, so leaks are observable rather than silent.

17. **Teardown is idempotent.** A second teardown of the same session is a no-op, not an error.

18. **Abandoned sessions are reclaimed.** A session that is neither used nor torn down is
    reclaimed by an explicit reclamation policy (idle timeout or explicit administrative
    action), and the reclamation is reported in the same form as an explicit teardown.

### 2.6 Error mapping

19. **Session and budget failures use the project's error-code scheme.** Budget failures fall
    in the `NOVA4xxx` category (ownership / memory / budgets); capability failures in
    `NOVA3xxx` (effects / capabilities); cancellation is reported as a first-class outcome
    rather than an error code.

## 3. Alternatives considered

| Alternative | Why rejected |
|---|---|
| One global session | No isolation, no per-agent attribution, and no way to attribute consumption or a failure to the agent responsible for it. Every agent would also inherit every other agent's grants. |
| Full multi-process isolation for every session | Too costly per session: process creation, address-space duplication and inter-process coordination would dominate the cost of small work, and it would make the agent interface slow for the common case of a single agent doing several requests. Reserved instead for untrusted workloads. |
| No session concept — requests carry their own grants | Loses the ability to accumulate and inspect state across requests, to attribute consumption, and to cancel a coherent unit of work. It also makes capability grants stateless, which removes the revocation semantics the Security Model needs. |
| Threads without cancellation, relying on the OS to kill stuck work | Cannot produce a structured result, cannot release accounted resources cleanly, and cannot distinguish "the agent stopped it" from "the work crashed". It also contradicts the cooperative-cancellation and safepoint decisions already recorded. |
| Out-of-memory kill when the budget is exhausted | An OOM kill destroys the session, all other in-flight work, and the diagnostic evidence, and it gives the agent no actionable information. The `OutOfBudget` error tells the agent what was requested, what was available and what to do. |
| Thread pools per session | One pool per session wastes threads and destroys the pooling benefit; the thread allowance is better expressed as a quota on a shared pool. |
| Let the agent request an unlimited budget | Defeats the purpose of a budget. Limits are granted explicitly by the host, and the agent's own requests are bounded by them. |
| Rely on reference counting to release session resources | Reference counting leaks resources that are not owned by a live reference but are still charged to a budget, and it makes teardown non-deterministic — which is exactly what the project must avoid for reproducible behaviour. |
| Charge budget consumption only at completion | Work that fails, is cancelled, or is aborted mid-flight would escape accounting entirely, which is precisely the case where the accounting matters most. |

## 4. Rationale

The proposal is built around one observation: the primary consumer of NOVA AI is a program we
do not control, running on a machine we share with it. Every property in §2 follows from that.

**Explicit sessions.** An implicit ambient session is convenient for a human running a single
tool, and unusable for a host serving several agents. Explicit creation makes grants
explicit, makes consumption attributable, and makes "no session, no budget" the default rather
than something to be remembered.

**In-process isolation with explicit budgets.** The alternative to in-process isolation is
process isolation, and the cost profile is decisive: process-per-session turns a
millisecond-scale interaction into a process lifecycle, which would make the agent interface
unusable for interactive work. In-process separation through arenas and capability sets
captures most of the security value at a fraction of the cost — provided that budgets are
enforced *before* allocation rather than after, and that the boundary between sessions is
never implicit. Process isolation remains available and is used where the Security Model
requires it, which is where the trust assumption is genuinely absent.

**Structured `OutOfBudget` instead of OOM.** The runtime decision that memory is a budget
(`ARCHITECTURE.md` §1, A4) already commits the project to failing in a controlled way. The
session model extends that commitment to the agent boundary: an agent that exceeds its budget
receives an error that names the limit it exceeded, the amount it asked for and the amount
available. That is actionable — the agent can reduce its request, request a different
configuration, or ask for a larger grant — whereas an OOM kill is a dead end that destroys
everything in flight. For a machine consumer, the difference between a diagnosable refusal and
an unexplained death is the difference between a recoverable error and a broken session.

**Budget observability.** An agent that cannot see its consumption will discover its budget by
exhausting it, which is the most expensive possible discovery method, and it will tend to
under-request as a result. Exposing consumption turns budgeting into a planning activity, and
it directly serves the project's own RAM-efficiency objective by pushing the agent towards
smaller requests.

**Safepoint-bounded cancellation.** Cancellation must be safe, and it must be prompt enough to
be useful for a long-running request. Safepoints — region boundaries and bounded loops
(ADR-0019) — are the points where the runtime knows it is in a consistent state and can
suspend work. Cancellation at arbitrary points would require the interpreter and the native
kernels to have a uniform unwind protocol, which is a substantially harder problem, and it
would make the native path's cancellation behaviour a divergence risk against the reference.

**Deterministic teardown.** The project's determinism principle (A6, and
`PROJECT_SPEC.md` §5.3) and its memory model both point the same way: resources are owned
explicitly and released explicitly. A session that ends must release everything it holds, and
must *say* what it released, so that a leak is a visible defect rather than a slow drift in
the host's memory. The same argument rules out reference counting, which is non-deterministic
and does not account for budget-held but unreferenced resources.

**Why this is a proposal and not a decision.** The model's *shape* is ready to be adopted, but
several elements are calibration questions that only measurement can settle: what a default
memory budget should be, how many threads a session should be allowed by default, what a
sensible wall-clock budget is, where the safepoint density should sit in the IR, and what
idle timeout is appropriate for reclamation. Committing to numbers now would be exactly the
failure mode ADR-0011 warns about. The proposal therefore fixes the structure and leaves the
constants open.

## 5. Consequences

### 5.1 Positive

* Every agent's resource consumption is attributable to a session, which makes the host's
  accounting, fairness and abuse-containment reasoning tractable.
* Budget overruns become recoverable, structured events rather than fatal errors, which is a
  large usability win for the machine consumer.
* Cancellation lets a host abandon a runaway request without killing the process or the other
  sessions.
* Deterministic teardown with a release report makes resource leaks observable and testable.
* In-process isolation keeps the agent interface fast while retaining a genuine security
  boundary.
* The model gives an agent the information it needs to plan: consumption against each limit,
  the session's grants, and the state of in-flight work.

### 5.2 Costs and negative effects

* Arena-per-session costs memory that a fully shared pool would not need, and reduces reuse
  across sessions; a session that performs many small requests will pay arena setup repeatedly
  unless the design supports arena reuse.
* Explicit session lifecycle is more ceremony for a human running a single command than an
  implicit session would be, and the tooling must therefore hide it where appropriate.
* Budget observability adds accounting overhead to the hot path if it is not implemented
  cheaply; the overhead must be measured rather than assumed.
* Cooperative cancellation requires safepoints to exist in the IR and in the generated kernels
  — a constraint on the IR design and on the kernel-synthesis allow-list (ADR-0016).
* Wall-clock budgets are inherently affected by machine load and scheduling, which can make
  them a source of nondeterminism in results; they must be excluded from any determinism
  guarantee.
* Four separate limits mean four separate kinds of failure to handle in the agent, and four
  separate error paths to specify and test.
* Abandoned-session reclamation requires a policy and a timer, which is a background mechanism
  with its own failure modes.

### 5.3 Risks and mitigations

| Risk | Mitigation |
|---|---|
| A session escapes its budget through an uncharged allocation path. | Budget charging is applied at the allocator boundary, not at call sites; the memory engine's pre-flight reservation rejects work it cannot afford, and the test suite includes budget-escape cases. |
| Budget enforcement is bypassed by the native path. | The native path uses the same runtime services and the same allocator, so budget accounting does not depend on which execution path is taken; this is checked by a conformance test across the reference and native paths. |
| Cancellation is too coarse to be useful, or too fine to be safe. | Safepoint placement is a calibration question to be answered by measurement, and safepoints are constrained to region boundaries and bounded loops where the state is known to be consistent. |
| Wall-clock budgets introduce nondeterminism into results. | Wall-clock budget state is excluded from determinism guarantees; determinism applies to computation, not to scheduling. |
| Session reclamation tears down a session that is still in use. | Reclamation requires the session to be idle for a defined interval and reports the reclamation; an explicit teardown takes precedence over reclamation, and both are idempotent. |
| Per-session arenas multiply memory overhead on small devices. | Arena reuse across sessions, and pool sharing within a session, are to be evaluated as part of the memory engine design under ADR-0011; the budget model makes the overhead visible rather than hidden. |
| Many concurrent sessions exhaust the shared thread pool. | The thread allowance bounds each session's occupancy of the shared pool, so admission fails with a structured error rather than oversubscribing the machine. |
| The proposal is adopted with uncalibrated constants. | §2 deliberately leaves the constants open; calibration is a measurement task under ADR-0011, and ratification of this ADR ratifies the structure, not the numbers. |

## 6. Compliance check

Verification is by specification inspection and, later, by session-behaviour testing, executed
as the following procedures (not recorded outcomes):

1. **The session attributes are specified.** Procedure: inspect the agent interface and runtime
   specifications for the session object and confirm it carries identity, capability set,
   memory budget, thread allowance, wall-clock budget and cancellation token.
2. **No implicit session exists.** Procedure: confirm that the runtime starts with no session
   and no budget, and that session creation is an explicit interface operation.
3. **Isolation rules are stated.** Procedure: confirm that the specification states separate
   arenas, separate capability grants and the absence of implicit shared mutable state between
   sessions, and that process isolation is reserved for untrusted workloads per
   `SECURITY_MODEL.md` §4.
4. **Budget errors are structured.** Procedure:
   `grep -rn "OutOfBudget" --include="*.md" .` and confirm the error carries the requested
   amount, the available amount, the limit and the limit's kind, and that its code lies in the
   `NOVA4xxx` category.
5. **Cancellation is safepoint-bounded.** Procedure: confirm that the IR specification
   (ADR-0019) defines safepoints at region boundaries and inside bounded loops, and that the
   cancellation semantics in the runtime specification reference exactly those points.
6. **Teardown is deterministic and reported.** Procedure: confirm the specification requires a
   release report enumerating released resources and returned budget, and that teardown is
   idempotent.
7. **Reclamation is explicit.** Procedure: confirm the specification states an idle-based
   reclamation policy and that reclamation produces the same report shape as an explicit
   teardown.
8. **Future automated check.** A future session test suite (working name
   `tests/runtime/session.rs`) is expected to assert: that a session exceeding its memory
   budget receives `OutOfBudget` rather than aborting; that a cancelled request releases its
   resources and leaves the session usable; that teardown reports all released resources and is
   idempotent; and that two sessions cannot observe each other's arenas or grants.

## 7. Status notes

* **Approved.** This ADR has been ratified. It is a complete, self-consistent model whose
  *structure* is now binding, with the numeric constants deliberately left open.
* **What ratification would cover.** The session attributes, the isolation rules, the four
  limits and their enforcement points, the structured `OutOfBudget` outcome, the
  safepoint-bounded cancellation semantics, and the deterministic teardown with a release
  report.
* **What ratification would not cover.** The default memory budget, default thread allowance,
  default wall-clock budget, the idle reclamation timeout, and the safepoint density in the
  IR. These are calibration constants to be set by measurement under ADR-0011 and recorded
  against this ADR or its successors.
* **Dependencies.** Depends on ADR-0015 for the interface operations this model is exposed
  through, ADR-0019 for safepoints and bounded control regions, and ADR-0013 for the single
  route to execution that the session model governs. The Security Model governs grants,
  revocation and the process-isolation boundary.
* **Open questions for the reviewer.** (a) Whether the thread allowance should be per-session
  or per-request within a session. (b) Whether a wall-clock budget should be a hard limit or a
  soft signal. (c) Whether a session may be suspended and resumed, and what state that
  implies for the budget accounting.
* **Evidence discipline.** This ADR makes no performance or capability claim. The model is
  approved on architectural grounds and is to be validated by measurement.
