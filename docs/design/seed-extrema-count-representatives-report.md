# Extremum/direction probe counts followed by rooted representatives

## Implemented development route

`LCBININT_REPRESENTATIVE_PROBES=critical-seeds` preserves the historical caustic
extrema and normal/tangent probe traversal. It first resolves probe counts using
the caustic-factor discriminant. An ambiguous count roots only that probe and
retains the resulting seeds. Candidate sequences remain separate by extremum
and direction; equal counts on different rays never justify merging them.

Considered candidates are ordered by source-ray offset. Each sampled
constant-count interval keeps its two endpoints as rooted representatives, so
both sides of every detected count transition are retained. Unselected probes
supply counts without image positions. Existing centre and critical-arc seeds
remain, and sequential flood fills skip already reached seeds as previously
implemented. Selection does not consult filled finite-image regions.

This is a sampled selection rule, not a proof of absence of caustic crossings
between probes, and not a finite-grid coverage certificate. Historical traversal
stops departed directions as before; this code does not expand that traversal.

No all-probe Newton transport is called. The earlier transport experiment and
its CLI switch were removed from this route. Native continuation helpers used
by separate existing diagnostic modes are retained.

## Evidence, 2026-10-12

Source checkout: `feature/boundary-error-and-discriminant-support`, dirty on
`b51c00c566667fc2ed1fe640543219f480642002`.
Final native SHA256:
`b03834dd83664cc9b556a085a37c72c6e8fb7a2072b67f619348c114f940dc87`.

Saved identical inputs, matched geometry grids and polar frontier, one CPU
thread, limb coefficient 0.5, approximation shortcuts disabled:

- nbin 256/512: 192 pairs, zero value or acceptance mismatches. Additional
  support quintics per grid: 4416 dense -> 1990 (45.1%).
- nbin 8/16, component refinement and outer correction disabled: 620 pairs,
  18 value discrepancies above 1e-10, maximum relative discrepancy
  0.0028300463, three acceptance discrepancies. Support quintics across both
  grids: 33728 -> 18188 (53.9%). Newton attempts zero.
- Unit core and boundary support: 2/2 pass.

More representatives did not efficiently resolve coarse coverage. Archived
pilot k3/k4/k5 results contain respectively 15/15/6 value discrepancies with
64.3%/73.7%/82.0% of dense support roots. Increasing roots toward the full
historical ladder is not an accepted solution to the requested optimization.
Pilot settings are exposed only by diagnostic
`--interval-representatives` / `LCBININT_PROBE_INTERVAL_REPRESENTATIVES` (2..8);
normal development selection uses two interval endpoints.

An initial high-resolution run rejected four acceptance flags despite identical
values after adding an inappropriate root-candidate-count equality gate.
`selected_point_images` admits candidates by residual (including near-caustic
candidates); its vector length is not an exact image-count certificate. Disk
seed membership is checked separately. The unnecessary gate was removed;
disagreement remains counted diagnostically, while the discriminant provides
the support count. The failed run is preserved as final-high-v1, not overwritten.

Single-run elapsed sums were essentially unchanged (high dense 12.554 s versus
selected 12.527 s; coarse selected 4.620 s). No speedup claim follows from these
single runs. Counts exclude centre and critical-curve roots.

## Acceptance and remaining work

The requested source-probe selection structure is implemented and agrees with
the dense route at sufficient resolution. The coarse-grid seed task is NOT
complete and defaults remain unpromoted. Source image counts cannot directly
identify every disconnected lattice fragment of a continuous image; these
counterexamples remain for any further selection design to address.

Artifacts under `tests/diagnostics/results/recal2026/`:

- `seed-count-intervals-final-high-20261012-v2`: accepted 192-pair comparison,
  unit log, source snapshots and hashes.
- `seed-count-intervals-final-coarse-20261012-v1`: 620 runtime rows and summary;
  reference rows are in `seed-arc-representatives-coarse-20261012-v1/baseline.json`.
- `seed-count-intervals-k3-20261012-v1`, k4, k5: failed selection pilots.
- `seed-count-intervals-final-high-20261012-v1`: rejected extra count-equality gate.

Reproduce sufficient-resolution comparison from repository root:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
LCBININT_PROBE_BUILD=/rogue1_8/nunota/lcbinint/build-boundary-support \
/home/nunota/.miniconda3/envs/myenv/bin/python \
-m tests.diagnostics.recal2026.seed_local_runtime_validation \
--output NEW_RESULT_DIRECTORY --high-resolution --matched-frontier --bins 256 512
```
