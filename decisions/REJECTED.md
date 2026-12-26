# Rejected / Do-Not-Revive Ledger — سجل التجارب المرفوضة

**Date created:** 2026-12-26 · **Companion to:** `PENDING_DECISIONS.md` and the
ADR index (`decisions/README.md`).

Rationale: rejection reasoning currently lives only inside long campaign
reports, so a future session can unknowingly revive an experiment that was
already measured and rejected. This ledger is the short, citable list. A row is
binding in the sense that **reviving any listed approach requires a new ADR
that explicitly supersedes the rejection and names the new evidence.**

| ID | Approach | Verdict | Evidence (source) | Why rejected | Revival condition |
|---|---|---|---|---|---|
| RJ-01 | DART scheduler revival (the experimental scheduling layer explored in the C-series) | Rejected — "do not revive" | `DART_C25_FINAL_REPORT.md` §J; C8 cache/scheduling report | No net gain over BF16 default path after measurement; added complexity without verified benefit | New ADR + fresh measurements on ≥2 CPU types showing material win |
| RJ-02 | Unified kernel (single fused GEMV path replacing scalar base + FMA variant) | Rejected — "do not revive" | `DART_C25_FINAL_REPORT.md` §J | Numerical qualification failed (strict Top-5 REJECTED); portability unverifiable on available hardware | New ADR; must pass tie-aware criterion if P-01 ratifies it, plus multi-CPU evidence (P-03) |
| RJ-03 | Strict Top-5 as *passing* numerical criterion for FMA path | REJECTED result stands | `DART_C25_FINAL_REPORT.md` §G/§I; ADR-0011 | Empirical failures on validation prompts | Only via P-01 outcome (tie-aware proposal), never by re-quoting old data |
| RJ-04 | Interpreter-first bytecode pipeline (historical) | Cancelled | `decisions/ADR-0003-interpreter-first-vs-native-first.md` | Superseded by phased native path at pivot | Already governed by ADR supersession map |
| RJ-05 | File-based module system (historical) | Superseded | `decisions/ADR-0008` → ADR-0030 | Capability catalogue replaced it | Already governed by ADR supersession map |

## Rules

1. Every campaign or phase report that rejects an approach adds a row here in
   the same change (mirrors the register's maintenance rule).
2. Rows are append-only; corrections are added as notes, never silent edits.
3. `PENDING_DECISIONS.md` rows that conclude with a rejection link to an `RJ-*`
   id on closure.
