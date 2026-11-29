# Triple source-disk versus algebraic value audit

## Result

Value-only is now compared with value-only, using the same audit technique as the binary check. Existing algebraic value wins 6 of 8 eligible smooth conditions. Diagnostic source-disk value wins the two regular rtol=1e-3 conditions (uniform and LD). The same source-disk route with gradients costs about4.4–11.0% more than the diagnostic source-only route on these eight conditions. This is a matched within-route overhead measurement; it is not a claim for contact/large or for the algebraic radial gradient path. Production code/defaults were not changed.

## Protocol and diagnostic specialization

CPU0, separate PreparedRegularSupport per policy, alternating route order; six warmups plus24 timed repeats of identical source, plus eight fresh prepared objects per policy. Thread CPU and wall times are retained. Timings include per-source support plus integration, excluding Python public API/frame/result overhead, object creation in warm runs and lens preparation already held by the object. Fresh timing includes state creation/query/destruction and lens preparation. Public point/hex shortcuts are not used.

Modes:0 existing algebraic radial value;3 current source-disk value+gradient under value_mesh policy;4 diagnostic source-disk primal-only. The overlay preserves the existing point-image enclosure and primal arithmetic, but skips Hessian/tangent construction and all per-image parameter derivatives. Outer source quadrature still carries zero-gradient bookkeeping, so this is not a fully optimized new production value backend. Mode4 gradient outputs are invalid placeholders and gradient-evaluation count is zero. It never falls back to the gradient radial path. Unsupported smooth-source cover conditions return ineligible before timing.

## Matched warm CPU/wall medians (ms)

| Case | rtol | limb | Algebraic value CPU | Source value CPU | Source value+gradient CPU | Gradient/source value | Algebraic value wall | Source value wall | Source gradient wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| regular | 0.001 | 0 | 0.0924 | 0.0833 | 0.0895 | 1.075x | 0.0918 | 0.0826 | 0.0889 |
| regular | 0.001 | 0.5 | 0.0783 | 0.0722 | 0.0753 | 1.044x | 0.0779 | 0.0716 | 0.0779 |
| regular | 0.0001 | 0 | 0.0816 | 0.1055 | 0.1171 | 1.110x | 0.0813 | 0.1053 | 0.1167 |
| regular | 0.0001 | 0.5 | 0.1014 | 0.1217 | 0.1339 | 1.100x | 0.1009 | 0.1215 | 0.1336 |
| far | 0.001 | 0 | 0.0341 | 0.0570 | 0.0630 | 1.106x | 0.0336 | 0.0565 | 0.0625 |
| far | 0.001 | 0.5 | 0.0345 | 0.0555 | 0.0614 | 1.107x | 0.0340 | 0.0551 | 0.0610 |
| far | 0.0001 | 0 | 0.0643 | 0.0743 | 0.0824 | 1.109x | 0.0636 | 0.0735 | 0.0817 |
| far | 0.0001 | 0.5 | 0.0518 | 0.0575 | 0.0631 | 1.097x | 0.0513 | 0.0571 | 0.0627 |

## Fresh prepared-object CPU medians (ms)

Shared static constants can already be initialized; these are fresh lens-prepared objects, not cold process startup.

| Case | rtol | limb | Algebraic value | Source value | Source gradient |
|---|---:|---:|---:|---:|---:|
| regular | 0.001 | 0 | 0.9892 | 0.9740 | 0.9772 |
| regular | 0.001 | 0.5 | 0.8363 | 0.8031 | 0.8308 |
| regular | 0.0001 | 0 | 0.7755 | 0.7959 | 0.7572 |
| regular | 0.0001 | 0.5 | 0.8597 | 0.9166 | 0.9329 |
| far | 0.001 | 0 | 0.7370 | 0.7482 | 0.7568 |
| far | 0.001 | 0.5 | 0.7880 | 0.8174 | 0.8666 |
| far | 0.0001 | 0 | 0.9257 | 0.9517 | 0.9589 |
| far | 0.0001 | 0.5 | 0.7542 | 0.7658 | 0.7706 |

## Accuracy and scope

The source primal-only and source gradient versions are bitwise identical in primal magnification, estimated error and point count in all eight conditions (24 repeated checks per condition; not192 independent physical cases). Source-only emits no derivative samples and returns no usable gradients. Both match the saved tight native radial value reference within combined estimated errors. The independent all-degree-ten point solver and dense1984-point quadrature checks from ../triple_disk_point_audit/REPORT.md remain applicable because the primal source arithmetic and nodes did not change.

The regular rtol1e-3 route uses24 source points; regular rtol1e-4 uses56. Far uses24 at both tolerances. All have four proved image branches. Source kernels reuse those image disks and correct the known roots instead of searching all polynomial roots from scratch. The binary source routine examined earlier instead uses a minimum80 samples with a general quintic solver, so source-integration results across binary/triple reflect implementation and sampling differences.

Contact and large, two profiles and two tolerances each (eight conditions), reject the required full-source cover. No source-integral speed is reported for them; zero output counters mean ineligible. No gradient-accuracy or whole-triple 30%-overhead claim follows.

## Reproduction

Compile stages.cpp with overlay first, then project src and src/lcbinint/magnification/algebraic_boundary/triple on the include path, using O3/C++17/no-fast-math/ffp-contract=off. Link the existing triple geometry object and magnification static library plus quadmath/pthread. Run run.py with OPENBLAS_NUM_THREADS=1 and PYTHONDONTWRITEBYTECODE=1. Raw JSON preserves all samples and unsupported conditions; source/library hashes are in provenance.json.
