# ADR-0020 — Naming: NOVA AI system, NOVA Surface Language optional component

| Field | Value |
|---|---|
| **ID** | ADR-0020 |
| **Status** | Approved (معتمد بالكامل) |
| **Date** | 2026-11-13 |
| **Deciders** | Project lead (ratification) · Architecture agent (draft) |
| **Approval evidence** | Ratified by the project lead (2026-11-12, selection D-06). |
| **Scope** | The project is NOVA AI; the optional textual surface is the NOVA Surface Language; tooling names are fixed. |
| **Related** | ADR-0012, ADR-0014, ADR-0017 · `README.md` §5 · `PROJECT_SPEC.md` §1, §8 |

## 1. Context

NOVA AI was founded with two names in circulation. `README.md` §3 and `README.md` §5 use
"NOVA AI" as the working name and "NOVA AI Computing Language" as the formal name; the same
page then describes NOVA as a language and NIR as "the binary container that stores NHIR/NLIR
on disk (`.nir`). Not a source language." The two names carried two different centres of
gravity, and the formal name pointed at the component that the pivot has just made optional.

The pivot (ADR-0012) changes what the project is: an AI-Native Computing System whose
primary interface is the NOVA Agent Interface, with a textual language as an optional
component (ADR-0014). A name that says "Language" is not a shorthand for that; it is a
contradiction of it, and it will be read as a statement of what the project is by every
reader who encounters it — including agents, whose reading of the documentation is the only
reading most agents will ever do.

The naming question is therefore not cosmetic. Names are the project's most durable
interface: they appear in the system, the tools, the file formats, the documentation and the
conversations of anyone using the project. Getting them right is part of making the pivot
intelligible.

Two constraints pull against a wholesale renaming. Brand continuity has value: NOVA AI is
already the name under which the project was announced, the repository exists under it, and
the format and tool names are derived from it. And the tooling names are already established
(`nova`, `novart`, `nova-vm`), with `novart` and `nova-vm` containing the substring "nova" in
lowercase — which reads well for those artefacts and should not be disturbed.

## 2. Decision

1. **The project is NOVA AI.** This is the project-level name, used for the system, the
   repository, the documentation set, the releases and all external communication. NOVA AI is
   an **AI-Native Computing System**.

2. **The optional textual surface language is referred to as the NOVA Surface Language.**
   This is the name of that component, to be used whenever the surface language is the
   subject. It is a *component* of NOVA AI, not the project.

3. **The historic name "NOVA AI Computing Language" is retired as the project-level name.**
   It is not used to describe NOVA AI as a whole. Where it appears in historical documents
   that describe the pre-pivot framing, it is retained only with an explicit historical
   annotation and a pointer to this ADR.

4. **Tooling names are fixed as follows:**

   | Tool | Role |
   |---|---|
   | `nova` | Driver: the primary command-line entry point for the tooling surface. |
   | `novart` | Runtime: the NOVA runtime library and its service entry points. |
   | `nova-vm` | Semantic Reference: the reference interpreter over the NOVA IR. |

5. **The extension set is fixed as follows**, and each extension continues to denote what the
   pivot says it denotes:

   | Extension | Artefact |
   |---|---|
   | `.nv` | NOVA Surface Language source (optional component). |
   | `.nvo` | Compiled module / object. |
   | `.nir` | NOVA IR container (the central representation, ADR-0013). |
   | `.nvm` | Model container (Model Storage). |
   | `.nvt` | Tokenizer file. |
   | `.nvd` | Dataset. |
   | `.nvc` | Training checkpoint. |

6. **"NOVA AI" alone always denotes the whole system; the components are named
   specifically.** The System is NOVA AI; the optional language is the NOVA Surface Language;
   the central representation is the NOVA IR; the interface is the NOVA Agent Interface; the
   reference implementation is the Semantic Reference. There is no unqualified "NOVA" used to
   mean the language, and no unqualified "NOVA IR" used to mean the container.

7. **The name does not imply a language, and the documentation must not reintroduce the
   implication.** Where the historic name appears in an active document, it is replaced by
   "NOVA AI" for the system or "NOVA Surface Language" for the component.

8. **The "NOVA AI Computing Language" string is preserved only as a redirect.** Users who
   search for the historic name must find a document that explains the change, rather than
   discovering a dead end or, worse, an outdated description of the project.

## 3. Alternatives considered

| Alternative | Why rejected |
|---|---|
| Keep the historic name ("NOVA AI Computing Language") as the project-level name | Perpetuates the wrong mental model. Every reader — human or agent — would be told the project is a language, immediately after the project decided it is not one. The name would also contradict the primary-surface role of the NOVA Agent Interface and the optional status of the language. |
| Rename the language to something unrelated to NOVA (for example, a separate brand) | Loses brand continuity for no benefit. The surface language is a component of NOVA AI; there is no conflict between the name of the system and the name of its component, and splitting them into unrelated brands adds confusion rather than removing it. |
| Rename the system as well, to something reflecting the AI-native framing | The system name is not the problem — "NOVA AI" is accurate and, after "Computing Language" is dropped, unambiguous. Renaming the project would discard established continuity in the repository, the tools and the formats for no gain. |
| Call the optional language simply "the NOVA language" | Ambiguous: readers would not know whether it refers to the system or to the surface. The qualifier "Surface" makes the distinction explicit and consistent with the project's role-based naming of the other components. |
| Rename the tools to match a new naming scheme | The tools are already established, already consistent with the system name, and have no "language" implication (`nova`, `novart`, `nova-vm`). Renaming them would break existing invocation knowledge for no communicative gain. |
| Treat `.nv` as the primary artefact of the project and rename the IR container extension | The IR container is the central representation (ADR-0013) and the agent-facing artefact; `.nv` is the optional surface's source. The extension set already encodes the pivot's priorities correctly and should not be disturbed. |
| Retire the language's name entirely by dropping the component | The component is retained as optional (ADR-0014) with defined purposes (debugging, assertions, human-readable expected outputs, regression fixtures). A retained component needs a name; removing the name while keeping the component produces exactly the ambiguity this ADR exists to remove. |

## 4. Rationale

The core observation is that a name is a claim about what a thing is. "NOVA AI Computing
Language" claims three things — that the project is a language, that "AI" is a qualifier of
the language rather than the nature of the system, and that "computing" is the language's
domain — and after the pivot all three are wrong. Keeping the name would mean that the
project's most widely replicated string contradicts its central decision, and the contradiction
would be repeated in every README, badge, package description, presentation and
conversation that uses the name. Correcting the name once is cheaper and more complete than
correcting the description everywhere while leaving the contradiction in place.

The chosen scheme separates the system from its components by qualification rather than by
disjoint branding. "NOVA AI" names the system; "NOVA Surface Language" names the optional
component; "NOVA IR" names the central representation; "NOVA Agent Interface" names the
public surface. The shared root communicates that these are parts of one system, and the
qualifier communicates what each part is. This is the same pattern the project already uses
in its technical identifiers — `nova.request/1`, `nova.events/1`, `nova.session/1` for
schemas and `NOVA0xxx`..`NOVA8xxx` for error codes — where the shared prefix unifies and the
suffix qualifies. The naming is therefore continuous with the project's existing conventions
rather than imported from outside them.

The decision not to rename the language to an unrelated brand is a deliberate rejection of
over-correction. The problem was never that "NOVA" and "language" coexist; it was that
"NOVA AI Computing Language" was used for the *system*. Splitting the language into a
separate, unrelated brand would solve a problem that does not exist and would break the
natural reading in which the surface language is part of NOVA AI.

The tooling names need no change for the same reason: `nova`, `novart` and `nova-vm` make no
claim about the product's nature. They are the commands an operator types, and they should
stay stable so that existing invocation knowledge keeps working. The extension set is likewise
left alone because it already encodes the post-pivot hierarchy correctly: `.nir` for the
central representation, `.nvm`/`.nvt`/`.nvd`/`.nvc` for the engine artefacts, and `.nv` for
the optional surface source.

Rule 8 is included because renaming a project creates a discoverability problem, and an
unaddressed discoverability problem becomes a support burden. Preserving the historic string
as a redirect keeps the people who already know the project able to find it and to learn what
changed.

## 5. Consequences

### 5.1 Positive

* The project's naming is consistent with its architecture, so no document contradicts the
  pivot.
* Agents reading the documentation get an accurate picture of the system's shape from its
  names alone.
* The component names are unambiguous, so "the NOVA IR" and "the NOVA Surface Language"
  cannot be confused with the system or with each other.
* Brand continuity is preserved: the repository name, the tool names, the extension set and
  the general recognition of "NOVA AI" are unaffected.
* Existing tooling invocation knowledge keeps working.
* The naming convention extends naturally to future components: a new component takes the
  NOVA root plus a qualifier, and the schemas and error codes already follow that pattern.

### 5.2 Costs and negative effects

* Every occurrence of the historic name in the document set must be revised, which is a
  non-trivial editing pass across the specifications.
* External references to the historic name — existing discussions, third-party write-ups,
  bookmarks — will not update themselves and will point at a renamed project.
* Two names for the optional component ("NOVA Surface Language" and informally "the NOVA
  language") will circulate informally, and the informal form can be mistaken for the system.
* Some readers may interpret the retirement of "Computing Language" as the abandonment of the
  language rather than the reclassification of the project, which requires explicit
  communication rather than a silent rename.
* The redirect requirement in rule 8 adds a maintenance obligation: a document that must be
  updated if the project's story changes again.

### 5.3 Risks and mitigations

| Risk | Mitigation |
|---|---|
| A stale occurrence of the historic name survives in an active document. | A terminology scan over the document set is part of the compliance check below, and each remaining occurrence must be either corrected or explicitly marked historical with a pointer to this ADR. |
| The rename is interpreted as the language being cancelled. | ADR-0014 is the governing decision for the language's status, and it retains the language as an optional component with defined purposes; the redirect document states this explicitly. |
| Informal usage of "the NOVA language" reintroduces the ambiguity. | The compliance check includes a scan for unqualified "NOVA language" and requires that any such occurrence be qualified as the NOVA Surface Language. |
| Tooling names are changed "for consistency" and break existing invocations. | Rule 4 fixes the tooling names, and any change requires a superseding ADR. |
| The IR-container extension is renamed by analogy with the retirement of "language". | Rule 5 fixes the extension set, and the IR container extension `.nir` continues to denote the serialised NOVA IR per ADR-0013. |
| The historic name is retired before the pivot is reflected elsewhere, leaving a different inconsistency. | The rename is applied in the same change set as the pivot-driven document revisions, so no intermediate state is published. |

## 6. Compliance check

Verification is by document inspection, executed as the following procedures (not recorded
outcomes):

1. **The historic name is retired as a project-level name.** Procedure:
   `grep -rn "NOVA AI Computing Language" --include="*.md" .` and classify each hit: it must
   either be inside a historical annotation that carries a pointer to this ADR, or be inside
   the redirect document itself. No hit may present it as the project's current name.
2. **The system name is used consistently.** Procedure: `grep -rn "NOVA AI" --include="*.md" .`
   and confirm the project-level usages refer to the system and the component usages refer to
   the NOVA Surface Language.
3. **The component name is used consistently.** Procedure:
   `grep -rn "NOVA Surface Language" --include="*.md" .` and confirm every reference to the
   optional language uses that term or an explicitly defined abbreviation.
4. **No unqualified "NOVA language" survives.** Procedure:
   `grep -rniE "\bthe NOVA language\b" --include="*.md" .` and confirm each hit is qualified or
   marked historical.
5. **Tool names are fixed.** Procedure:
   `grep -rnE "\bnovart\b|\bnova-vm\b" --include="*.md" .` and confirm the three tools are
   `nova` (driver), `novart` (runtime) and `nova-vm` (semantic reference), with no fourth
   tool name introduced and no change to these three.
6. **Extensions are fixed.** Procedure: `grep -rnE "\.nv\b|\.nvo\b|\.nir\b|\.nvm\b|\.nvt\b|\.nvd\b|\.nvc\b" --include="*.md" .`
   and confirm each extension is used consistently with the artefact it denotes.
7. **The redirect exists.** Procedure: confirm that a document reachable from the repository
   root explains the historic name, states the current naming, and points to ADR-0012 and
   ADR-0014.
8. **Future automated check.** A future documentation-lint suite (working name
   `tests/docs/naming.rs`) is expected to assert that the document set contains no unqualified
   use of the historic project name, and that the tool and extension identifiers appear only
   in their defined roles.

## 7. Status notes

* **Approved in full.** Ratified by the project lead (2026-11-12, selection D-06).
* **Approved content.** The project name NOVA AI and its description as an AI-Native
  Computing System; the component name NOVA Surface Language; the retirement of "NOVA AI
  Computing Language" as the project-level name; the fixed tooling names `nova`, `novart` and
  `nova-vm`; and the fixed extension set `.nv`, `.nvo`, `.nir`, `.nvm`, `.nvt`, `.nvd`,
  `.nvc`.
* **Required follow-through.** The document set must be revised in the same change set as the
  pivot-driven specification updates, and a redirect document must exist for the historic
  name.
* **Not decided here.** Whether the machine-readable identifiers for the schemas and error
  codes are renamed to match — they already follow the `nova.*` convention, and no change is
  proposed here.
* **Interaction with the other decisions.** This ADR gives names to the entities introduced by
  ADR-0012 (the system), ADR-0013 (the central representation), ADR-0014 (the optional
  surface) and ADR-0015 (the public interface). It does not change any of their content.
* **Evidence discipline.** This ADR makes no performance or capability claim.
