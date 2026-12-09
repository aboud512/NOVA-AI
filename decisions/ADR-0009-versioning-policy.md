# ADR-0009 — Versioning policy: language/toolchain versus file formats and ABI

| Field | Value |
|---|---|
| **ID** | ADR-0009 |
| **Status** | Approved (معتمد بالكامل) |
| **Date** | 2026-11-13 |
| **Deciders** | Project lead (ratification) · Architecture agent (draft) |
| **Approval evidence** | Ratified by the project lead, session of 2026-11-13, by transcription of the session brief (see decisions/README.md §Change log). |
| **Scope** | How versions are assigned and how compatibility is defined across the NOVA toolchain, the optional surface language, the binary file formats, the request/response schemas, and the NOVA ABI. |
| **Related** | ADR-0001, ADR-0005, ADR-0006, ADR-0007, ADR-0010 · `NOVA_IR_SPEC.md`, `MODEL_FORMAT_SPEC.md`, `RUNTIME_SPEC.md`, `STRUCTURED_REQUEST_SCHEMA.md`, `AGENT_ERROR_CODES.md` |

## 1. Context

NOVA AI is an AI-Native Computing System whose components are consumed independently and at different rates by different parties: an agent produces a Structured Request; the compiler lowers it to the NOVA IR (NIR) and serialises it to a `.nir` container; the runtime loads artifacts and links against the "NOVA ABI v0"; the engines read `.nvm` models, `.nvt` tokenizers and `.nvd` datasets; and the toolchain speaks JSON to agents through versioned schemas.

Those components have very different lifetimes. A toolchain release supersedes the previous one quickly. A model file, a tokenizer, or a dataset shard may outlive several toolchain releases and must remain readable. A runtime ABI, once deployed, must stay stable across language changes so that already-built artifacts keep working.

A single global version number forces all of these to move together: improving the toolchain would then force a "new version" of the model format, of the dataset format, of the schemas, and of the ABI, whether or not anything in them changed. That is the failure mode this policy exists to prevent.

Compatibility in this project is also shaped by an AI-facing requirement: an agent must be able to ask "what version of this contract am I talking to, and what will you do with a field I send that you do not understand?" and get a definite answer rather than a guess.

## 2. Decision

The decision recorded here is a **proposal**; it is not in force until this ADR is ratified.

### 2.1 Versioned artefacts and their version lines

| Artefact | Version line | Scheme |
|---|---|---|
| NOVA toolchain (`nova`, `novart`, `nova-vm`) | toolchain version | SemVer |
| Optional surface language | language version | SemVer |
| `.nir` container | container version | independent, integer major/minor |
| `.nvm`, `.nvt`, `.nvd`, `.nvc` containers | per-format container version | independent, integer major/minor |
| Request/response schemas | per-schema version in the schema id | `nova.request/1`, `nova.request.result/1`, `nova.error/1`, `nova.events/1`, `nova.session/1`, `nova.capabilities/1`, `nova.ir/1` |
| NOVA ABI | ABI version | independent; stable within a major version ("NOVA ABI v0") |

### 2.2 Independent versioning of formats and schemas

Each binary format is versioned **independently of the toolchain and of the language**, so that a format can live longer than the toolchain that produced it. Each request/response schema carries its own version inside its schema identifier, so a consumer can detect exactly which contract it is speaking without parsing the payload.

The version line of a format is *not* a counter of releases of the toolchain. A format version changes only when the format itself changes.

### 2.3 The NOVA ABI is versioned separately and is stable within a major version

The NOVA ABI is a separate version line from both the language and the toolchain. Within a major ABI version, the binary contract between compiled NOVA code and the runtime does not change. A change that would break that contract requires a new major ABI version, and artifacts built against the previous major version must either continue to work through a compatibility path or be rejected with a clear diagnostic.

### 2.4 Forward-compatible reader rules

* **Readers must skip unknown sections and unknown optional fields.** A reader that encounters a section or field it does not understand skips it and continues, leaving it intact if it rewrites the file.
* **Readers must reject unsupported major versions explicitly.** A major version mismatch is an error with a distinct, reported cause — never a best-effort parse.
* The two rules are not in tension: skipping applies to *unknown* content within a supported major version; an unsupported major version is an error.

### 2.5 Every artifact records what it depends on

Every artifact records the **producer version** and the **schema versions it depends on**. For containers this is a header field; for JSON payloads this is the schema id plus an explicit producer field. This makes it possible to answer, for any given artifact, which toolchain produced it and under which contracts it was validated — without needing to guess from content.

### 2.6 Error codes are versioned with their contract

The stable error code space (`NOVA0xxx` lex/syntax through `NOVA8xxx` engines/formats) is part of the public contract. A code is never reused for a different meaning, and a code is never renumbered; a retired code is documented as retired. Retirements and additions are recorded with the contract they belong to.

## 3. Alternatives considered

| Alternative | Outcome | Reason |
|---|---|---|
| **A single global version for everything** | Rejected | It forces simultaneous breaking changes across unrelated artefacts. A toolchain improvement would bump the model format, the dataset format, the schemas, and the ABI, invalidating artifacts that did not actually change and breaking consumers for no semantic reason. |
| **Date-based versioning (CalVer)** | Rejected | Harder to reason about compatibility: a date says when something shipped, not what may change. Compatibility decisions need a statement about *breaking* versus *non-breaking*, which SemVer's major/minor/patch already encodes. |
| **Versioning formats with the toolchain** | Rejected | Model files and datasets routinely outlive the toolchain that created them; coupling their version to a toolchain release makes old data unreadable for no reason. |
| **No versioning, "internal format only"** | Rejected | The formats are part of the public, agent-facing contract; agents produce requests and consume JSON, and a stable versioned contract is what makes those interactions reliable. |
| **Always tolerate unknown major versions** | Rejected | A reader that guesses at an incompatible major version can silently misinterpret data. Explicit rejection is the safe failure; the project already requires format readers to reject malformed files rather than proceed. |
| **Versioning only the schema ids, with no container versioning** | Rejected | The binary containers carry structural meaning (section layout, offsets, checksums) that must evolve; the JSON schema id covers payloads, not container layout. |
| **SemVer for binary formats as well** | Partially adopted | The semantic meaning of major/minor/patch is used, but binary formats use integer major/minor rather than the full SemVer triple, because a container has no notion of a "patch" that a consumer can ignore: every byte of the container is significant. |

## 4. Rationale

* **Independent version lines reflect independent lifetimes.** A format that changes only when its own contract changes can be read by any later toolchain that still supports that major version.
* **Stable ABI within a major version protects deployed artifacts.** Compiled artifacts must survive a toolchain upgrade; that guarantee only holds if the ABI has its own line.
* **Explicit rejection beats tolerant misparsing.** A wrong answer that looks right is worse than a clear error, especially in a system whose outputs feed into a user's application.
* **Producers are recorded.** Without a producer version, a bug report is unactionable; with it, an artifact can be traced to the toolchain that created it.
* **Schema ids make contracts self-describing.** An agent that reads `nova.request/1` knows the contract without an out-of-band negotiation step — a property the AI-Native direction depends on.
* **Stable error codes are how failures become actionable.** A numeric code in a documented range survives restructures of the error machinery; a prose message does not.

## 5. Consequences

### 5.1 Positive

* A toolchain upgrade does not invalidate models, tokenizers, datasets, or checkpoints.
* Compatibility decisions become mechanical: same major version and unknown fields → proceed; different major version → reject with a stated reason.
* Agents can rely on a stable, self-describing contract surface.
* Error codes remain meaningful across releases and across component reorganisations.

### 5.2 Costs and negative effects

* Several independent version lines must be tracked and reported: the toolchain version, the language version, up to five container versions, seven schema versions, and the ABI version. Every artifact header must carry several of them, and every bug report must mention them.
* Readers must implement the skip-unknown / reject-major rules correctly in every format; getting this wrong in one reader is a silent interoperability defect.
* Keeping older major versions readable forever requires retaining old parsing code, which accumulates.
* The producer version recorded in an artifact ties artifacts to specific toolchain builds, so reproducibility claims must distinguish "same source + same toolchain version" from "same source + any toolchain".

### 5.3 Risks and mitigations

| Risk | Mitigation |
|---|---|
| A reader silently mis-parses an unsupported major version | The rejection path is a distinct, tested code path per format; a format reader must have a test that asserts explicit rejection with the correct reported cause. |
| The skip-unknown rule hides a corrupt section | Skipping applies to *unknown* sections and fields only; a section whose checksum fails is an error. The two rules must be implemented separately and tested separately. |
| Version lines drift out of alignment between the toolchain and the formats it writes | Each writer stamps the container version and the producer version from a single source of truth in the code; the dependency manifest records the supported container versions of the toolchain. |
| The error-code space grows without discipline | Codes are allocated from the documented ranges by category, never reused, and never renumbered; additions are recorded with the contract they belong to (`AGENT_ERROR_CODES.md`). |
| Version proliferation confuses agents | The agent-facing JSON payloads carry their schema id; the capability catalog (ADR-0008) is where the versions of the available surfaces are enumerated for discovery. |

## 6. Compliance check

Verification is by inspection of the normative documents and by future format test suites. No result is claimed here.

1. **Format versioning is independent:** `grep -n -E 'version|major|minor' spec/ir/nir-format.md MODEL_FORMAT_SPEC.md` must locate a container version in each format spec, and those specs must not state that the format version equals the toolchain version.
2. **Schema ids are versioned:** `grep -rn 'nova.request/1\|nova.request.result/1\|nova.error/1\|nova.events/1\|nova.session/1\|nova.capabilities/1\|nova.ir/1' .` must locate every schema id, and each occurrence must carry the trailing `/1` major.
3. **Reader rules are stated:** `grep -n -i 'skip' spec/ir/nir-format.md MODEL_FORMAT_SPEC.md` must locate the skip-unknown rule; `grep -n -i -E 'reject|major version' spec/ir/nir-format.md MODEL_FORMAT_SPEC.md` must locate the explicit-rejection rule.
4. **Producer version is recorded:** `grep -n -i 'producer' spec/ir/nir-format.md MODEL_FORMAT_SPEC.md` must locate the producer-version field in every container header.
5. **ABI version is separate:** `grep -n 'NOVA ABI' RUNTIME_SPEC.md` must locate the ABI version statement, and it must not be expressed as the toolchain version.
6. **Future test suites (not yet written):** `tests/format/versioning/` — for each container format: unknown-section skip, unknown-optional-field skip, unsupported-major explicit rejection, checksum-failure rejection (distinct from skip), and producer-version round-trip.

## 7. Status notes

**Approved.** The versioning policy is ratified.

Open items that this ratification does not settle: whether the ABI gains a compatibility path across a major version or only a clean rejection; whether the language version and the toolchain version are one number or two; whether schema ids carry a minor component beyond the current `/1`; and how retired error codes are documented.

Ratifying this ADR ratifies the independence of the format and schema version lines. Any proposal to unify them under the toolchain version requires a new ADR.
