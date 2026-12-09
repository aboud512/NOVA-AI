# ADR-0002 — Bootstrap implementation language (Rust) — scope limited to the toolchain

| Field | Value |
|---|---|
| **ID** | ADR-0002 |
| **Status** | Approved (معتمد بالكامل) |
| **Date** | 2026-11-13 |
| **Deciders** | Project lead (ratification) · Architecture agent (draft) |
| **Approval evidence** | Rust ratified by the project lead as the bootstrap language (2026-11-12). Scope narrowing to the toolchain applied by the pre-execution correction (2026-11-13). |
| **Scope** | Which programming language implements the NOVA compiler toolchain and the runtime core, and — equally important — which implementation questions this decision deliberately does *not* settle. |
| **Related** | ADR-0001, ADR-0007, ADR-0010, ADR-0028 · `COMPILER_SPEC.md`, `RUNTIME_SPEC.md`, `PROJECT_SPEC.md`, `SECURITY_MODEL.md` |

## 1. Context

NOVA AI is an AI-Native Computing System. Before any of it can exist, the compiler toolchain and the runtime core must be written in some host language. This is the bootstrap problem: the system cannot be written in NOVA until a compiler and a runtime for NOVA exist.

The properties the host language must provide for the components in question are:

* **Memory safety without a garbage collector.** The compiler front end (parser, resolver, type checker) and the runtime manipulate raw buffers, IR arenas, and untrusted input. The language must make out-of-bounds access and use-after-free impossible-by-default rather than merely unlikely.
* **Deterministic behaviour.** The same input must produce the same output, byte for byte, on every run (deterministic compilation is a project requirement).
* **No heavyweight build or dependency machinery.** The toolchain must be buildable on the reference environment (Nobara/RHEL-family, x86-64) without a large external build graph.
* **Direct control over low-level memory and threads**, because the runtime owns the memory engine, the thread pool, and the native code generator.

The candidate set was small: C, C++, Rust, or the NOVA surface language itself.

## 2. Decision

### 2.1 Rust implements the compiler toolchain

The following are implemented in Rust:

* **Frontend** — lexer, parser, resolver, type checker, effect checker, lowering to the NOVA IR (NIR).
* **IR builder and validator** — construction and structural validation of the typed, non-Turing-complete dataflow graph, and serialisation to the `.nir` container (ADR-0001).
* **Optimizer** — the pass pipeline over NIR.
* **Backend and native code generator** — target instruction selection, register allocation, and emission of machine code, with no LLVM or Clang in the code-generation path.

### 2.2 Rust implements the runtime core and `nova_core`

The runtime core — the part of the runtime that is not expressible in the NOVA surface language — is implemented in Rust. `nova_core` provides the primitives the surface language cannot yet express efficiently: raw memory operations, the thread pool, file descriptors, and the syscall surface. `nova_core` is the **only** component permitted to touch the operating system directly; all other NOVA code reaches the OS through runtime services gated by capabilities.

### 2.3 What this decision explicitly does *not* decide

**The implementation language of the compute engines and the hand-written kernels is not decided here.** The Memory, Tensor, Inference, Training, Quantization, and Dataset engines, and the hand-written scalar / SSE2 / AVX2 kernels behind the execution tiers (Scalar (reference), SSE2, AVX2 (FMA), AVX-512 (optional future), NEON (future)), may need a different language than the one that fits a compiler front end — for example a language whose inline-assembly or SIMD-intrinsic story is better suited to kernel authoring, or a language that makes reproducible bit-level control easier.

That question is **delegated to ADR-0028** and is deliberately left open here. This ADR must not be read as implying that the engines are, or are not, written in Rust.

### 2.4 Dependency posture

The compiler and the runtime core use the Rust standard library plus a minimal, explicitly allowlisted set of system-interaction primitives, in line with ADR-0010. Every dependency is recorded in the manifest with its version, licence, and role.

## 3. Alternatives considered

| Alternative | Outcome | Reason |
|---|---|---|
| **C** | Rejected | Memory-safety risk is unacceptable in a hand-written compiler of this size. A parser, a type checker, and a register allocator are exactly the code shape where manual memory management produces latent corruption bugs, and such bugs in a compiler are indistinguishable from compiler bugs for the user. |
| **C++** | Rejected | The build and template complexity cost is high relative to the benefit, and the safety story is only marginally better than C when ownership is manual. Rust provides comparable control with a stronger default. |
| **NOVA / NSL itself as the bootstrap language** | Rejected | Chicken-and-egg. Bootstrapping is only meaningful after the IR and a runtime exist; before that, a NOVA compiler cannot be compiled. Self-hosting remains a later goal (a stretch goal after the Phase 0–3 exit criteria), not a starting point. |
| **A managed language (Java, Go, C#)** | Rejected | Adds a managed runtime to the process footprint and to the dependency surface for a system whose entire premise is precise control of memory, layout, and thread affinity; also weakens the "thin, auditable OS boundary" property. |
| **A proof-assistant-hosted or formal DSL implementation** | Rejected | Practical build fragility in the reference environment, disproportionate effort for Phase 1–3, and no offsetting benefit for the components decided here. |

## 4. Rationale

* **Memory safety is a correctness requirement, not a style preference.** The compiler parses untrusted input and the runtime executes artifacts produced by an agent. Rust's ownership model makes the large classes of lifetime bugs that a C implementation would carry structurally impossible, without imposing a garbage collector that would undermine the runtime's own budget model.
* **The compiler is a deterministic function.** Rust has no ambient nondeterminism in the language, which makes "same input → byte-identical artifact" achievable through discipline rather than through constant vigilance about hidden global state.
* **Zero-cost abstractions suit a layered system.** The compiler has a strict layer structure (frontend → IR → optimizer → backend) and the runtime has a strict OS boundary. Rust's module and trait systems express those boundaries at zero runtime cost, and the type system makes an upward dependency a compile error rather than a review finding.
* **Fitting the toolchain is what matters.** The compiler is a large, complex, long-lived program with a big state space. Rust's cost is concentrated in learning and in fighting the borrow checker; that cost is amortised over a codebase that will be maintained by agents, for which compile-time guarantees are worth more than terse source.
* **Leaving the engines open is honest.** Pretending one language answers every question would produce a decision that is either wrong or unclear in intent. Delegating it keeps the decision verifiable: this ADR can be checked against what it actually says.

## 5. Consequences

### 5.1 Positive

* The toolchain and runtime core have a single, uniform host language, so the build graph and the review practice are uniform.
* Compile-time guarantees extend to the code that handles untrusted input.
* The engine-language question stays open, so the engine design can be driven by the actual constraints of the kernels (bit-exactness, SIMD intrinsics, layout control) rather than by an accident of history.

### 5.2 Costs and negative effects

* Rust has a nontrivial learning curve, especially the borrow checker, for anyone (human or agent) contributing to the compiler.
* The codebase will carry a style that is distinct from the language NOVA itself expresses, and the "write the standard library in NOVA" goal becomes harder to justify for components whose host is Rust.
* Choosing the toolchain language and the engine language separately means two toolchains, two sets of build rules, and two sets of reviewer expectations — a real coordination cost that must be managed by the build-order constraints in the architecture document.
* FFI boundaries between Rust and whatever implements the engines must be specified precisely, and a poorly specified boundary becomes a source of ABI drift (relevant to the "NOVA ABI v0" contract and to ADR-0009's versioning policy).

### 5.3 Risks and mitigations

| Risk | Mitigation |
|---|---|
| The delegated engine-language decision (ADR-0028) lands late and blocks engine work | Phase planning must schedule ADR-0028 before the first engine implementation task; the architecture document's build-order constraint `nova-lang → nova-compiler → novart+nova_core → engines` is enforced in CI. |
| Unsafe Rust accumulates in `nova_core` | `nova_core` is a small, explicitly audited surface; the unsafe surface is expected to be minimal, reviewed, and confined. The security model references it as the only OS boundary. |
| Two-language FFI drift between Rust and engine components | The engine interface is defined as a versioned C-ABI contract (op descriptors and shape structs) before either side is written; ABI changes follow ADR-0009's versioning rules. |
| The compiler's borrow-checker friction slows agent-authored contributions | Keep the front end in one crate with a narrow ownership discipline, and expose the compiler as a library plus a JSON CLI so agents interact with the stable schema surface rather than with Rust internals. |

## 6. Compliance check

Verification is by inspection of the normative documents plus future build-level checks. No result is claimed here.

1. **Constraint recorded:** `grep -n 'X6' PROJECT_SPEC.md` must locate the constraint stating that the bootstrap language is limited to the Rust standard library plus `libc`, and it must cite ADR-0002.
2. **Layer ownership recorded:** `grep -n 'nova_core' ARCHITECTURE.md` must locate the statement that `nova_core` (Rust) is the only component that reaches libc, and `grep -n 'Rust' ARCHITECTURE.md` must locate the runtime-core statement.
3. **No LLVM in the code-generation path:** the dependency policy in ADR-0010 and `PROJECT_SPEC.md` constraint X1 must remain consistent with this decision; `grep -rn 'llvm' PROJECT_SPEC.md` must show only prohibition statements.
4. **Scope guard:** this ADR must contain no statement about the implementation language of the compute engines; the delegation must be visible to ADR-0028. A reviewer check is that `grep -n 'ADR-0028' decisions/ADR-0002-bootstrap-implementation-language.md` locates the delegation, and that ADR-0028 exists and is the sole owner of that question.
5. **Future checks (not yet performed):** the build must produce a toolchain with no dependency outside the allowlist recorded in the dependency manifest; `cargo metadata` must show a dependency set matching that manifest, and a CI job must fail on any dependency that is not allowlisted.

## 7. Status notes

**Approved.** Rust is the implementation language for the compiler toolchain and for the runtime core / `nova_core` primitives.

The approval was narrowed by the pre-execution correction of 2026-11-13: this ADR deliberately **does not** settle the implementation language of the compute engines or the hand-written kernels. That question belongs to ADR-0028. Any later attempt to extend the Rust decision to the engines must be recorded as an amendment to ADR-0028, not to this ADR, so that the two scopes stay independently reviewable.
