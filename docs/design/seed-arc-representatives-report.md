# Rooted representatives for sampled critical arcs

## Implementation (2026-10-12)

Development mode `LCBININT_REPRESENTATIVE_PROBES=critical-seeds` now retains
one rooted support probe for each sampled inside critical arc and each definite
image count encountered on that arc. The first eligible probe in the historical
support traversal supplies the representative. The ladder begins at half of the
available source-disk room. Later probes with the same arc/count use the
caustic-factor count without a quintic solve. An ambiguous count or an uncovered
probe still adds only its own roots. Centre images and existing critical-point
seeds remain available; no whole-epoch restart is introduced.

These groups are sampled arc/count groups, not certified connected image
components. Equal counts do not establish image identity or finite-grid
connectivity. In particular, this does not prove complete coarse-grid coverage.

Cartesian and polar fills now exhaust the frontier from one seed before
considering the next. Their visited run registries are reused. An already
reached seed is skipped. Cartesian trace expectations were updated for this
explicit change in traversal order; visited-cell checks remain in place.

## Observed results

Native SHA256: `76c21ae806a7e100865b8e643cdee218f702f779de47ea812c3c1989b08e3448`.
Checkout baseline: `b51c00c566667fc2ed1fe640543219f480642002`, dirty development
branch `feature/boundary-error-and-discriminant-support`.

Matched grid/frontier, saved source/lens inputs, one CPU thread, linear limb
coefficient 0.5, shortcuts disabled:

- nbin 256/512: 192 dense-versus-reduced pairs; magnifications exactly equal,
  acceptance mismatches zero. Additional support root requests per grid:
  4416 dense versus 864 representative (19.6%). Earlier reduced version: 626.
- nbin 8/16, component refinement and outer correction disabled: 620 pairs.
  Value differences above 1e-10 decrease from 37 to 29; no newly failing value
  cases. Maximum relative difference remains 0.003617972; acceptance mismatches
  remain nine. This is an improvement, not coarse-grid scientific acceptance.
- Dense reference before/after sequential traversal: no value differences above
  1e-10; maximum 2.93e-16; acceptance mismatches zero.
- Unit core and boundary support: 2/2 pass. The initial core failure was the
  obsolete assertion that all seed runs precede the first frontier pop.

Single-run high-resolution elapsed sums are essentially equal between dense and
representative variants. They do not establish a new speedup claim.
Support request counts exclude mandatory centre and critical-curve roots.

Artifacts:
`tests/diagnostics/results/recal2026/seed-arc-representatives-high-20261012-v1/`
contains inputs, worker outputs, summary, unit log and source hashes/snapshots.
`tests/diagnostics/results/recal2026/seed-arc-representatives-coarse-20261012-v1/`
contains the 620-case paired outputs and comparison against saved v6 results.

Reproduction from repository root:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
LCBININT_PROBE_BUILD=/rogue1_8/nunota/lcbinint/build-boundary-support \
/home/nunota/.miniconda3/envs/myenv/bin/python \
-m tests.diagnostics.recal2026.seed_local_runtime_validation \
--output NEW_RESULT_DIRECTORY --high-resolution --matched-frontier --bins 256 512
```

Defaults remain unpromoted. Remaining work is to decide whether the residual
coarse fragments should receive additional targeted probes or be handled by the
resolution/error-estimate design. No continuous coverage audit was required in
this runtime path.

## Follow-up: unresolved fragments and rejected repair

The user rejected treating the remaining 29 coarse discrepancies as completion.
A finer grouping by extremum/direction still left 22 value discrepancies and
required 46% of dense support quintics. This does not solve the problem.

An experiment instead transported representative images to every skipped probe
using the existing verified Newton continuation. On the 620 coarse comparisons,
values and acceptance matched dense seeds; on 192 high-resolution pairs values
also matched exactly. Coarse support quintics were 14796/33728 (43.9%); Newton
continuation additionally accepted 18928 probe requests and cost 36.97 ms.
One coarse elapsed sum was 4.715 s versus dense 4.641 s (+1.6%); one high-resolution
sum was 12.584 s versus 12.562 s (+0.2%). These are single runs, not speedup evidence.
This computes locations for every probe and does not implement the requested
minimal representative-seed strategy. It is therefore NOT adopted as a runtime
repair. It is isolated behind `LCBININT_SEED_PROBE_TRANSPORT_AUDIT=1` (diagnostic
script `--transport-audit`), OFF by default even in critical-seeds mode.

Raw experiments: `seed-direction-representatives-coarse-20261012-v1`,
`seed-transport-coarse-20261012-v1`, `seed-transport-high-20261012-v1` under
`tests/diagnostics/results/recal2026/`. The transport runs predate the diagnostic
flag separation; their native hashes identify that experimental build.

The runtime strategy still has 29 coarse discrepancies. Neither all-probe
transport nor broad continuous certificates are accepted substitutes for
selective additional work using already explored image cells. The seed task
remains unresolved at coarse resolution.
