# Triple critical-pair derivative kernel

Branch: experiment/algebraic_boundary. Base HEAD: f19406aef5096b45e19e642df8ec10db31bba6a6. Existing dirty work was preserved.

## Result

Implemented a shared mean/squared-gap Jacobian for all eight parameter derivatives, degree-six deflation, frozen Mobius chart transport, radius/point coefficient reuse, and a fixed-physical-angle critical density. Value-only integration remains on its incumbent path. The new production branch handles positive minima after a gap closes; real negative gaps before closure still use the incumbent kernel. It does not complete all image-joining optimization.

Double is the normal coefficient/parameter arithmetic. Scalar coefficient packets can locally promote to long double or binary128 when the pair cannot reproduce the original physical field. These are not eight-component high-precision AD packets. No claim about promotion frequency is made.

## Accuracy

- Retained canonical comparison: 86/86 original and 24/24 perturbed conditions passed; all eight components use absolute/relative comparison budget 1e-4 + 2e-4*abs(reference). This is validation, not an adaptive derivative error contract.
- Independent saved value differences: 14 components, 28 step pairs passed; maximum budget ratio 0.5761.
- Additional saved independent differences: 12 analytic conditions / 24 comparisons against 12 unique converged pairs passed. Raw value calls were reused because the primal implementation did not change.
- Local original-equation binary128 reference: 18 accepted critical models, 162 eight-component physical point jets including 108 moved-basis jets; 8 models declined safely.
- Added root-pair and critical-pair CTest targets.
- An all-8-point angular quadrature failed hard low-mass conditions. The candidate uses 16 points for physical-end cells and 8 for interior cells; failed variants and raw outputs are retained.

## Timing

Same direct point inputs, atol=0, U or linear LD=0.5, rtol 1e-3/1e-4. CPU0, thread CPU clock, prepared state per route, four warm calls then 24 rotated/reversed calls; three rounds, ELF namespaces isolated. CPU frequency was not controlled. Below are medians of per-round paired percentage changes; negative means slower. Small changes are not robust universal speed claims.

| Case | LD | rtol | gradient time reduction (%) |
|---|---:|---:|---:|
| contact | 0.0 | 0.001 | -0.7 |
| contact | 0.0 | 0.0001 | 0.7 |
| contact | 0.5 | 0.001 | -0.2 |
| contact | 0.5 | 0.0001 | 0.1 |
| large_contact | 0.0 | 0.001 | -1.5 |
| large_contact | 0.0 | 0.0001 | -0.2 |
| large_contact | 0.5 | 0.001 | 2.6 |
| large_contact | 0.5 | 0.0001 | 2.4 |

The <=30% derivative-added-cost target remains unmet. This is a numerically checked foundation with only small measured savings, not a major speedup. In particular U uses the incumbent derivative calculation; its fluctuations are a control for timing variability.

## Analytic moment experiment

pair_moments.hpp expands the analytic quartic cofactor and integrates the critical square-root factor with exact asinh/acosh and square-root moments. Three synthetic shrinking gaps (1e-3,1e-6,1e-10) matched independent high-order numerical values and derivatives. None of the 18 accepted physical models passed the conservative local-disk eligibility test, so this experiment is NOT wired into production and has no claimed runtime benefit.

## Remaining work

Treat the real-root gap immediately before image connection as a pair shared by the two adjacent positive arcs. This is distinct from selecting the two endpoints of a positive arc. Reuse already-polished endpoints and completeness results. Validate both sides against the original physical equation, then measure whether the shared gap actually removes LD angular work. Do not loosen requested value tolerance or introduce derivative-relative mesh refinement.

## Artifacts

- Candidate binary: critical-end16.so; SHA256 71bde79502a2357ecd94ddeba8d8ab5060c09bda0354b73607a05a0ed1f1e960
- Matrix: end16-holdout.json, end16-new.json
- Timings: end16-benchmark.json, end16-benchmark-repeat2.json, end16-benchmark-repeat3.json
- Independent FD: saved-fd.json, fresh-fd-accepted.json
- Before headers: before/
- All rejected prototype binaries/logs retained. No commit or push performed.

## Final native verification

Release native build completed. Full CTest: 26/26 passed. Built Python API: 88 physical gradient components passed independent finite-difference comparison (maximum budget ratio 0.21074). The first four primal result fields were identical before/after for all 24 perturbed conditions. Source snapshots and hashes are in after/ and source-hashes.json; phase.diff compares only this turn against saved starting headers.
