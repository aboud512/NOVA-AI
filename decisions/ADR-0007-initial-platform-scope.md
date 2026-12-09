# ADR-0007 — Initial platform scope: Linux x86-64

| Field | Value |
|---|---|
| **ID** | ADR-0007 |
| **Status** | Approved (معتمد بالكامل) |
| **Date** | 2026-11-13 |
| **Deciders** | Project lead (ratification) · Architecture agent (draft) |
| **Approval evidence** | Ratified by the project lead, session of 2026-11-13, by transcription of the session brief (see decisions/README.md §Change log). |
| **Scope** | The first supported operating system and CPU architecture, the reference environment, and the rule that the operating system is reached only through a thin audited `nova_core` layer. |
| **Related** | ADR-0002, ADR-0004, ADR-0010 · `RUNTIME_SPEC.md`, `SECURITY_MODEL.md`, `BENCHMARK_PLAN.md`, `PROJECT_SPEC.md` |

## 1. Context

The project's success criteria are hardware-specific: models must run on CPU-only devices with small RAM budgets, across hardware profiles from `HP-LEGACY` (SSE2-era desktop) to `HP-MODERN`, with `HP-ARM` and `HP-TINY` as additional classes. That breadth does not mean the *first* implementation must span every platform: it means the architecture must be portable in principle and narrow in practice.

The engineering reality is that a runtime that owns its own memory management, thread pool, file mapping, and cancellation needs a real operating system underneath it, and that each additional OS means another process model, another loader path, another I/O implementation, and another ABI surface to keep stable. The platform decision therefore determines the size of the surface that must be correct before anything else can be.

The reference environment is fixed by the project constraints: Nobara Linux 44 (Fedora-family), x86-64, on a Dell Latitude 5480 with an Intel Core i5-7200U (AVX2 + FMA, no AVX-512) and 16 GB RAM. The architecture and hardware-profile documents already treat x86-64 as the primary development and benchmark target and mark `HP-ARM` as a later phase.

## 2. Decision

The decision recorded here is a **proposal**; it is not in force until this ADR is ratified.

### 2.1 The first supported platform is Linux x86-64

| Item | Value |
|---|---|
| OS family | Linux (reference environment: Nobara Linux 44, Fedora/RHEL-family) |
| Architecture | x86-64 |
| libc | glibc |
| Kernel baseline | Linux kernel >= 4.15 |
| GPU | not required; no GPU path is in scope |
| Reference hardware | the `HP-SKY` profile of the reference device, with `HP-LEGACY`, `HP-MODERN`, and `HP-TINY` as additional profile classes on the same architecture |

The kernel baseline is a *floor* for the supported environment, not a requirement for the development machine.

### 2.2 Windows and ARM64 are deferred

Windows support and ARM64 support are deferred to the platform-expansion phase. `HP-ARM` (ARM64, NEON) remains a defined hardware profile and a later target in the roadmap; it is out of scope for the first implementation, while the architecture keeps the extension points open — a new backend emitting target instructions against the same engine interface, and NEON listed as a future execution tier.

### 2.3 No GPU requirement

No success criterion may require a GPU. A GPU backend may be explored later as an *optional* backend behind the same engine interface; it may never become a dependency of a core path.

### 2.4 The OS is reached only through a thin, audited `nova_core` layer

The operating system is **never the execution engine**. All NOVA code reaches the OS through runtime services, and the runtime reaches the OS through `nova_core`, which is the only component permitted to call into libc. `nova_core` covers exactly three things:

1. **Syscalls and the raw OS surface** — file descriptors, `mmap`/`munmap`, process and thread primitives.
2. **The thread pool** — worker creation, scheduling, and join semantics.
3. **File-descriptor management** — open, read, write, seek, close, and the mapping operations the file-backed weight arena depends on.

The layering rule is one-directional: `nova_std` → `nova_core` → libc, with no upward dependencies. Effects (`pure mem io fs net unsafe`) are declared statically and enforced at runtime against a capability manifest, so an NOVA program cannot reach the OS except through a granted capability.

### 2.5 Consequences for portability

Platform-specific behaviour is confined to `nova_core` and the native code generator. The semantic layer — types, IR semantics, the runtime contract, the engine interfaces — must contain no x86-specific behaviour; SIMD appears only behind dispatch boundaries, with a safe fallback to the scalar path when a feature is missing or mis-detected.

## 3. Alternatives considered

| Alternative | Outcome | Reason |
|---|---|---|
| **Linux + Windows from day one** | Rejected | It doubles the ABI and runtime surface before the core exists: a second loader path, a second thread model, a second file-mapping strategy, and a second set of capability-enforcement points. Every one of those is a place a defect can hide, and none of them advances the primary objective. |
| **macOS first** | Rejected | There is no parity with the reference lab: the reference device, the reference kernel, the reference glibc, and the hardware profiles are Linux/x86-64. Making macOS the first target would move the project away from its own reference environment. |
| **Bare metal / a custom kernel or microkernel** | Rejected | Out of scope. It would multiply the project surface enormously (drivers, a bootloader, an interrupt path) and divert effort from the compiler, runtime, and engines that are the actual objective. |
| **Windows first** | Rejected | Same reasoning as "Linux + Windows from day one", and it contradicts the fixed reference environment. |
| **ARM64 (aarch64) first** | Rejected for the first implementation | `HP-ARM` is a defined target but the reference hardware, the reference toolchain verification, and the benchmark corpus are x86-64. NEON is a future execution tier; the backend seam exists now, so the deferral costs a phase rather than a redesign. |
| **A portable abstraction layer over the OS with multiple back ends** | Rejected as a starting point | Building the abstraction across platforms before any single platform works produces an untested abstraction and an untested implementation. The abstraction is instead derived from the single working case, which is the normal way to get a usable seam. |
| **Depending on a system allocator everywhere** | Rejected | See ADR-0004: it forfeits the budget accounting that the memory engine exists to provide. |

## 4. Rationale

* **One platform done correctly beats several done approximately.** The project's success criteria are about the *system* behaving well under a memory budget on real hardware; platform breadth is not among them.
* **The reference environment is already fixed.** Working against the reference device is what makes the hardware profiles and the benchmark plan meaningful.
* **A thin OS boundary is a security property.** If `nova_core` is the only component that can reach the OS, then the capability enforcement of the runtime is auditable in one place. Widening the platform multiplies the number of places that must be audited.
* **The semantic layer stays portable by construction.** Keeping x86-specific behaviour out of the semantics means that adding a target later is a backend task, not a rewrite.
* **No GPU keeps the criteria honest.** A GPU path would change the memory model entirely and would make the RAM-constrained objective untestable on the reference device.

## 5. Consequences

### 5.1 Positive

* The scope of the first implementation is bounded and reviewable.
* The capability model has a single, auditable enforcement point.
* The hardware-profile system is exercised on the architecture where the profiles are defined.
* Later platforms are added as backends behind existing seams rather than as rewrites.

### 5.2 Costs and negative effects

* Users on other platforms cannot use the first version at all; the project is inaccessible to a meaningful fraction of potential users until the expansion phase.
* The `nova_core` layer must be written carefully: it is small, but it is the boundary on which memory safety, capability enforcement, and portability all rest.
* Platform-specific behaviour that leaks into the semantic layer is expensive to undo later, so a discipline of containment is required from the first commit rather than retrofitted.
* Linux and glibc-specific behaviour (signal handling, page-fault behaviour, `mmap` semantics) becomes part of the implicit specification and must be written down explicitly.
* The deferred platforms carry schedule risk: ARM64 support in particular depends on a backend and NEON kernels that do not yet exist.

### 5.3 Risks and mitigations

| Risk | Mitigation |
|---|---|
| Platform-specific behaviour leaks into the semantic layer | The layering rule is enforced structurally: only `nova_core` may depend on libc, and only the native code generator may emit target instructions; the build-order constraint in the architecture document is checked in CI. |
| `nova_core` grows into an unexamined convenience layer | Its surface is limited to the three categories of §2.4; every addition must justify itself against the OS boundary rule, and the security model names `nova_core` as the audited boundary. |
| Linux/glibc-specific behaviour is assumed rather than specified | The runtime spec must state the POSIX and glibc behaviours the implementation relies on, so a later port knows exactly what must be re-established. |
| ARM64 deferral turns into a redesign | The extension point is defined now — a new backend emitting target instructions against the same engine interface, with NEON as a future execution tier — so the port is a new implementation behind a stable contract. |
| Windows support is requested early by users | A request for it requires its own ADR and a stated scope; it may not be adopted informally because "the code is mostly portable" is not an argument that survives contact with a loader and a thread model. |

## 6. Compliance check

Verification is by inspection of the normative documents and by future build and CI checks. No result is claimed here.

1. **Platform statement:** `grep -n -E 'Linux|x86-64|glibc|4\.15' PROJECT_SPEC.md` must locate the constraint naming the initial platform and the kernel baseline; `grep -n 'ADR-0007' PROJECT_SPEC.md` must locate the citation.
2. **Deferred platforms are recorded as deferred:** `grep -n -E 'Windows|ARM64|aarch64' ROADMAP.md ARCHITECTURE.md` must locate the deferral statements and the `HP-ARM` profile definition; `grep -n 'HP-ARM' PROJECT_SPEC.md` must locate the profile row.
3. **OS boundary is single-layered:** `grep -n 'nova_core' ARCHITECTURE.md` must locate the statement that `nova_core` is the only path to libc, and `grep -n 'libc' ARCHITECTURE.md` must show no other component reaching libc directly.
4. **No GPU dependency:** `grep -n -E 'GPU|CUDA' PROJECT_SPEC.md` must locate only statements that no success criterion requires a GPU and that a GPU backend is optional.
5. **Future checks (not yet performed):** the CI matrix runs the test suite on the reference environment; a dependency audit of the runtime crate confirms that only `nova_core` links libc; a portability lint flags any use of a target-specific intrinsic outside the native code generator.

## 7. Status notes

**Approved.** The initial platform scope is ratified.

Open items that this ratification does not settle: whether the kernel baseline of 4.15 is the right floor for the reference environment, whether glibc is the only supported libc or whether musl is also targeted, whether the file-backed weight arena may be used on every filesystem (it requires `mmap` semantics that some filesystems do not provide), and whether a non-x86-64 build is permitted to compile in any form (the proposed answer is no, for the first phase).

Ratifying this ADR ratifies the deferral of Windows and ARM64; changing the deferral requires a new ADR.
