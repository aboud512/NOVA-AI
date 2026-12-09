# `bench/` — the benchmark artefacts

This directory holds the artefacts of the benchmark harness
(`crates/nova-bench`, Phase 3, unit P3-W6) under the protocol of
`BENCHMARK_PLAN.md`.

```
bench/results/<date>/<profile>/<benchmark-id>/result.json
```

## What is written here

* `result.json` — the §8 result document: the schema id, the benchmark
  id, the run id, the hardware profile, the seeds, the command line, the
  configuration, the **raw samples** of both arms of the paired
  comparison, the summary statistics of each arm, the status, and the
  captured environment.

## What is **not** written here

* **No benchmark result is committed.** `bench/results/` is ignored by
  the repository's `.gitignore`; the artefacts are local observations of
  one machine under one configuration.
* **No engine benchmark is run.** No engine exists. The engine
  benchmarks of the catalogue (`BM-TENSOR-GEMM-AVX2`, `BM-MEM-BUDGET-LIMIT`)
  stay `planned` in the registry, and no artefact is produced for them.
* **No performance claim.** The samples are the harness's own
  observations; they are recorded and are not a published figure. A
  figure requires a run id, a ratified threshold (ADR-0011) and an
  acceptance by the project lead.

## Running the harness

The harness runs as a test by default and writes to a temporary
directory:

```
cargo test -p nova-bench
```

Writing into this directory is opt-in:

```
NOVA_BENCH_WRITE=1 <a harness invocation that targets bench/results>
```
