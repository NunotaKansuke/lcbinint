# Value-controlled triple gradients: shared arithmetic optimization

## Contract and status

The requested design controls the primal integral error only; derivative finite differences are development checks, not production stopping criteria. The explicit value_mesh route already follows that stop rule. This change removes derivative error arithmetic which was still executed inside its smooth source-disk kernel. Strict remains available and the public default is unchanged: promoting the value-controlled route for all triples remains unfinished because the measured large-source derivative discrepancies persist. No derivative tolerance was loosened to claim a speedup.

## Binary implementation inspected

- `algebraic_boundary/fused_gradient.hpp:47-50`: value tolerances choose the production fused mesh, finite gradients are not precision-certified.
- `algebraic_boundary/source_disk_gradient.hpp:17-45,57-66`: physical point-image Jacobian derivatives share inverse/shear quantities; normalized source-disk coordinates avoid rho area cancellation; only primal differences select order.
- `tangent/fused_k.hpp:64-114`: value and tangents share deflated root-pair point evaluation.
- `tangent/fused_k.hpp:117-168`: material endpoint motion regularizes parameter-dependent radial bounds.
- `tangent/fused_gaussian.hpp:88-177`: accepted value panels can use fixed Gaussian tangent replay, with order based on the primal rule and geometry, not derivative error.

## Adopted changes

The unchecked source-disk point kernel now computes the seven implicit tangent RHS with ordinary binary64 complex arithmetic sharing the already computed inverses, shear and Hessian. It retains the same physical point-root enclosure and primal magnification roundoff bounds. Derivative Hessian bounds, derivative ball arithmetic, angular/radial derivative error propagation and derivative interpolation-error ledgers are skipped in this policy. Angular opposite-point pairing and nested source point reuse remain. Strict uses the previous bounded arithmetic. Public value-only sampling is untouched.

Tests directly compare checked/unchecked physical point magnification and its bounds bitwise, and compare all seven analytic tangents. Identical-history old/new value_mesh runs are bitwise identical in primal values/errors and work counts for 128 queries; derivative differences in paired timing data are at most 1.64e-12. Thus the accepted improvement does not come from a coarser mesh.

## Final timing matrix

CPU0 pinned, single thread; C++ complete per-source support plus direct integral; prepared lens data reused. One warm call and all eight nearby sources per condition, alternating policy order. Median thread CPU and wall ms are both retained. Python model dispatch/imports excluded. Before is the immediately preceding value_mesh C ABI. No VBM timing claim in this phase. Old/new measurements run together; do not compare absolute times against earlier reports with different host frequency/load.

| Case | rtol | limb | Value CPU | Old VM CPU | New VM CPU | New/Value | Old VM wall | New VM wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| regular | 0.001 | 0 | 0.0795 | 0.1198 | 0.0736 | 0.926x | 0.1194 | 0.0740 |
| regular | 0.001 | 0.5 | 0.0823 | 0.1198 | 0.0711 | 0.864x | 0.1193 | 0.0707 |
| regular | 0.0001 | 0 | 0.0994 | 0.2543 | 0.1385 | 1.393x | 0.2540 | 0.1391 |
| regular | 0.0001 | 0.5 | 0.1018 | 0.2501 | 0.1308 | 1.285x | 0.2503 | 0.1304 |
| contact | 0.001 | 0 | 0.7472 | 1.7220 | 1.8280 | 2.446x | 1.7285 | 1.8346 |
| contact | 0.001 | 0.5 | 1.0135 | 2.4237 | 2.4193 | 2.387x | 2.4332 | 2.4289 |
| contact | 0.0001 | 0 | 0.9657 | 2.7897 | 2.6177 | 2.711x | 2.8000 | 2.6241 |
| contact | 0.0001 | 0.5 | 1.4988 | 3.7669 | 3.8309 | 2.556x | 3.7831 | 3.8494 |
| large | 0.001 | 0 | 0.9119 | 1.4765 | 1.4347 | 1.573x | 1.4856 | 1.4530 |
| large | 0.001 | 0.5 | 1.2103 | 2.7872 | 2.7802 | 2.297x | 2.7979 | 2.7915 |
| large | 0.0001 | 0 | 1.1033 | 2.6249 | 2.6275 | 2.381x | 2.6366 | 2.6360 |
| large | 0.0001 | 0.5 | 2.1311 | 9.3007 | 9.1494 | 4.293x | 9.3400 | 9.1760 |
| far | 0.001 | 0 | 0.0499 | 0.1432 | 0.0854 | 1.712x | 0.1425 | 0.0846 |
| far | 0.001 | 0.5 | 0.0371 | 0.1111 | 0.0615 | 1.658x | 0.1107 | 0.0616 |
| far | 0.0001 | 0 | 0.0534 | 0.1033 | 0.0603 | 1.128x | 0.1029 | 0.0599 |
| far | 0.0001 | 0.5 | 0.0480 | 0.0977 | 0.0545 | 1.136x | 0.0973 | 0.0541 |

5/16 conditions meet the 1.3x target in this run. This is not a universal overhead claim. Regular at 1e-3 can be faster with gradients because the gradient route uses the proved normalized source-disk quadrature while the value-only route uses its existing radial integral; this is not a measurement of free derivatives on identical kernels. Contact/large do not use the changed smooth route, and their timing variation is not an algorithmic improvement from this patch.

## Validation

- 22/22 targeted CTest cases pass, including the expanded smooth-source point derivative/primal-bound check.
- Public API regression checks pass, including value-only derivative isolation and both explicit gradient policies.
- 128 old/new value-only queries are bitwise identical in values/errors and work counts.
- 128 old/new value_mesh queries with identical preparation histories are bitwise identical in values/errors and work counts.
- 64 incumbent strict gradient comparisons pass combined reported errors.
- 288 strict finite-difference comparisons at actual rtol=1e-3/1e-4 pass the established error-plus-FD allowance. The preceding phase saved 144 independently evaluated tight-flux FD references at two step sizes; those unchanged references are reused.
- All 288 value_mesh derivatives are finite, but 112 exceed the tight FD diagnostic (1e-4 + 2e-4 abs(FD)); this count is unchanged. No inaccurate case is excluded from timings or marked precision-checked.

## Difficult-case diagnosis and rejected candidates

The large uniform Y derivative still has a wrong sign at rtol=1e-3. Large LD Y is approximately -0.6881 while the tight-flux reference is approximately -0.8767. A diagnostic differentiating the coarse value_mesh result itself agrees with the returned LD derivative around -0.6881 when work counts remain unchanged (see discrete-fd.json). This is evidence that a parameter-sensitive error in the primal approximation must be addressed through the representation/geometry; merely changing arithmetic precision or the derivative stopping flag does not solve it. Uniform additionally differs from the derivative of its coarse moving value mesh because the legacy multi-event path holds radial motion fixed. It is not established that this is the sole cause.

Exploratory C ABI binaries and logs are retained (timings are diagnostics, not final matched claims):

- Material motion on all uniform event intervals: strict checks pass, but the coarse value_mesh difficult-case error is not resolved. Not adopted.
- Direct Gaussian replay with 14/64 points on accepted panels: adds cost; some contact derivatives improve, large and nearby large remain inaccurate. A straight replay transplant is insufficient. Not adopted.
- Fixed nested 31-node radial replay: reuses previous nodes and improves contact, but leaves large errors and increases cost. Not adopted.
- Double endpoint Newton polishing: does not resolve the large discrepancy. Not adopted.
- A fitted hyperbolic radial map combined with all-event material motion: no sufficient difficult-case improvement. Not adopted.
- Cyclic primary-lens changes with full physical gradient pullback: original large LD at 1e-4 can drop from roughly 17.7% worst relative discrepancy to about 0.03–0.16%, at lower diagnostic cost. The nearby large case becomes worse for some components (up to about 6.2 relative). Frame choice sensitivity is observed; no FD-driven automatic frame selection was added.

These trials identify coordinate/root-pair regularization and local primal representation as the remaining target. They do not establish a reliable replacement for the current large-source derivative path. The all-triple transfer requested by the user and the universal 30% target remain unfinished. No user approval is needed for further implementation; no commit or push was made.

## Reproduction

Build with the existing build-triple-native directory and TMPDIR pointing to this directory/compiler-tmp. Run the targeted CTest suite, public test, verify scripts and benchmark.py. C ABI compile command, source/native hashes, checkout and runtime are in provenance.json. Final validation logs have -final suffix where a final rerun was needed. Intermediate benchmark and failed timing-parity log are preserved; the corrected timing-parity-final log distinguishes differing prepared-state histories from the independent bitwise parity check.
