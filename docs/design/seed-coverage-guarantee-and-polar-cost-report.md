# Seed coverage guarantee and Polar cost audit — 2026-10-12

## Status

Experimental continuous-component seed certificate implemented and audited. Warm static performance is approximately preserved. Cold and changing-geometry performance remains slower; this is not a production/default promotion. Boundary-error estimation and nbin policy were not advanced in this step. Bennett delta_c=0.15 and existing resolution guards remain.

## What is certified

For a positive-mass binary lens, the lens map is proper away from its poles. A connected component of the preimage of an open source disk containing no critical point maps onto that disk as a local covering. Thus a regular source probe supplies an image in every such component. Components containing critical points are covered separately by certified critical-curve arcs lying inside the disk.

Critical curves are enclosed with outward arithmetic and Rouché root counts: four disjoint simple-root disks or disjoint 2+1+1 / 2+2 clusters exhaust the degree-four critical polynomial. Pole exclusion, validated branch correspondence, source-map bounds, and signed distance derivatives establish interval coverage. Ambiguous intervals alone are refined. Inside curve bounds never substitute for an inside physical-disk witness.

Regular probe positions use Krawczyk inclusion, distinct image boxes, an independently enclosed 3/5 image count, and a source-map enclosure strictly inside the source disk. Geometry normalization includes native rounded masses/origins. Unsupported arithmetic, contact ambiguity, or exhausted budgets returns unresolved. Cached witnesses and calculations are retained; unresolved cases do not replay the old probe ring.

This certificate is conditional continuous image-component completeness. It is not a flux-error bound, universal acceptance for all inputs, or a theorem that each continuous component yields one connected coarse-grid set. A failed certificate must remain unproven.

Flags: `LCBININT_REPRESENTATIVE_PROBES=critical-seeds` and `LCBININT_CRITICAL_SUPPORT_CERTIFICATE=1`. Global lattice checking is separately opt-in through `LCBININT_SEED_LATTICE_CERTIFICATE=1` or the per-grid coverage flags. Defaults were not changed.

## Polar diagnosis and correction

Polar spent 95.1% of baseline target time in fill and only 2.09% in support root solves. Removing support roots therefore has a small overall effect; it does not remove the integrated mesh.

A real reachability inconsistency was found: component grouping used eight neighbours, but the Polar frontier passed only the same radial span to adjacent angular columns, giving four-neighbour reachability. Two omitted diagonal pixels were reproduced. The binary certified route now forwards the radial span extended by one cell at both ends, using the existing queue, visited registry and weights. No extra root solve or second global fill is needed.

Eight original/reflected nbin=16/64 cases match the dense-seed reference after this correction. The independent global lattice diagnostic adds zero repairs in these cases. Cell counts and 64-bit fingerprints are diagnostic comparisons, not a formal full-set equality proof.

An outside-cell cache was also measured: it reduced map calls but increased lookup cost and elapsed time. It was removed.

## Paired warm static performance

Five geometries, two grids, nbin=16/64, three serial fresh-process repeats and 64 target epochs per workload: 3840 target epochs per mode. Geometry was warmed using a different source trajectory. Times below sum per-workload median elapsed times, with the same native build, inputs, refinement and limb darkening.

| Grid | Dense seed baseline | Reduced, uncertified | Certified + diagonal frontier |
|---|---:|---:|---:|
| Cartesian | 0.438279 s | 0.377731 s | 0.367294 s |
| Polar | 2.811705 s | 2.718808 s | 2.747867 s |

Certified versus dense baseline: Cartesian 16.2% shorter, Polar 2.3% shorter. Versus the reduced uncertified route: Cartesian 2.8% shorter, Polar 1.1% longer. These small differences are bounded pilot observations, without confidence intervals.

Additional support quintic requests, using the same median aggregation: Cartesian 38171 → 779 → 0; Polar 38307 → 796 → 0. Mandatory centre-image solves are excluded and still required. All 3840 target support calls were certified. Maximum relative magnification difference was 4.16e-16; target/warmup lattice fingerprints had zero mismatches.

## Remaining performance limit

Three geometries, two grids, nbin=16, four epochs and two repeats: certified/uncertified time ratios were 2.17 for cold calls, 1.30 for short warmed trajectories, and 2.29 when s changed each epoch. All 48 calls per regime certified; values agreed to 2.01e-16 or better. This is a changing-s microbenchmark, not a full orbital-motion campaign.

Filtered outward ball jets, reusable phase bounds, certified continuation proposals and lazy curve derivatives reduced changing-geometry overhead from the earlier approximately 4.8-fold result to 2.3-fold. The user's speed-preservation requirement is therefore met only approximately for long static trajectories, not universally. Do not promote this route as production-ready solely on the warm result.

## Independent and failure-path evidence

- Source audit: 112/112 continuous critical certificates and regular-centre checks; zero 70-digit witness violations. Critical witnesses numbered 0–4.
- Geometry audit: 4092 high-precision trajectory/source-box checks, zero violations. Of 1134 rounded-geometry count queries, 1126 resolved with zero accepted mismatches; eight remained unresolved.
- Equal-mass cluster audit: 35/40 proposals accepted, 980 independent 80-digit root/disk/map/count checks with zero failures; five proposals remained unresolved.
- Near-limb contact audit: all eight ambiguous contact cases remained unresolved, as required.
- Regular-probe fallback audit: eight near-fold centre cases certified using one additional full solve each. The general candidate budget is four; this measurement does not establish a universal one-solve maximum.
- Applied global lattice audit: all 112 magnifications equalled the dense reference with component refinement disabled on both routes. Cartesian coarse coverage resolved 56/56; Polar resolved 49/56 and seven exhausted the 65536-box budget. All seven reported converged=false. This expensive diagnostic concerns the coarse grid, not all adaptive refinement or area-error acceptance.

## Reproducibility

Native SHA256: `0fb75807886b673ffcae9dd8dd550e7cf9effa84e8f753f8f5468c0448eacc8d`.
Baseline HEAD: `b51c00c566667fc2ed1fe640543219f480642002`.
Branch: `feature/boundary-error-and-discriminant-support`.
Final source/native snapshot and audit index: `tests/diagnostics/results/recal2026/seed-coverage-final-20261012/manifest.json`.

Final artifacts: profile-v6, cost-v5, source-v18, geometry-v4, cluster/contact-v3, representative-fallback-v2, Polar-fragment-v5 and applied-certificate-v4, all dated 20261012 under tests/diagnostics/results/recal2026. Logs, inputs and summaries are retained there.

## Next decision

Seed completeness has a concrete conditional proof and the observed Polar omission is fixed. Changing-geometry certification overhead remains open. Keep the strict route experimental and report this limit before moving to area-error estimation; do not substitute convergence-by-doubling nbin for an error bound.
