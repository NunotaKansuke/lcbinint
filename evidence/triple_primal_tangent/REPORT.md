# Triple moving-boundary derivative optimization

## Outcome

Accepted the transported angular mixed derivative, nested value-controlled angular integration, cyclic image-arc matching, and a requested-value-budget geometric reuse gate. No value-only field/integral computation changed. The derivative-added-cost <=30% objective is NOT met. This is a measured 20-31% whole-call reduction in several loose-tolerance contact cases, with much smaller improvement in others.

## Mathematical change

At a physical angular arc use theta=mean+h*x and differentiate the regularized density R*h*sqrt(phi/(1-x*x)). Both radial and parameter angular motion enter phi before division by its square root. In notation A=theta_p (including radial coordinate motion V), B=theta_R, C=d_R A:

    q_p = phi_p + phi_R V + phi_theta A
    q_Rp = phi_Rp + phi_thetap B + (phi_RR+phi_Rtheta B)V
           + phi_R V_R + (phi_Rtheta+phi_thetatheta B)A + phi_theta C

The transported q_p and q_R vanish with phi at a regular moving limb. This removes the artificial fixed-angle singularity before quadrature; it does not remove genuine physical caustic singularities. Full circles and the existing special critical charts retain their established kernels.

Angular stages reuse cached 3/7/15/... samples and select order from value convergence only (.05 times requested rtol). Reuse checks test the physical boundary/intensity interpolant with .025 times requested value rtol instead of a fixed 1e-6. All eight derivatives are transported but never provide a relative-error refinement gate. This is an empirical validated replay policy, not a certified final-gradient error bound.

Cyclic matching is necessary because image arcs change array order at the angular seam. A 2pi phase shift alone does not match image identities. Matching the cyclic permutation and phase permits reuse that the previous checker unnecessarily rejected. Original-equation witnesses still gate the interpolant.

## Controlled performance

Direct point integration, same inputs, atol=0, requested rtol 1e-3/1e-4, uniform or linear LD=0.5. Same CPU0; thread CPU timer; separate prepared states; isolated ELF namespaces; four warm calls followed by 24 rotated/reversed route samples. Three sequential rounds, CPU frequency uncontrolled. Reported reductions are medians of paired per-round ratios, including geometry preparation and value work in the gradient call. Parameter point-jet counts are operation counts, not CPU attribution.

| Case | LD | rtol | Time reduction | Point jets before -> after |
|---|---:|---:|---:|---:|
| contact | 0.0 | 0.001 | 1.5% | 1092 -> 1100 |
| contact | 0.0 | 0.0001 | 1.9% | 875 -> 874 |
| contact | 0.5 | 0.001 | 21.7% | 10309 -> 5600 |
| contact | 0.5 | 0.0001 | 2.7% | 8411 -> 6507 |
| large_contact | 0.0 | 0.001 | 20.6% | 1157 -> 733 |
| large_contact | 0.0 | 0.0001 | 18.2% | 1051 -> 697 |
| large_contact | 0.5 | 0.001 | 30.8% | 20624 -> 10006 |
| large_contact | 0.5 | 0.0001 | 4.3% | 20068 -> 17637 |

For large LD at 1e-3, point jets fell 20624 -> 10006 (51.5% fewer), and the whole gradient call fell about 30.8%. This does NOT mean the derivative adds only 30% over value: the remaining measured added cost there is about 331%. Strict LD remains the main performance gap.

## Validation and limits

- Original 86 + perturbed 24 conditions passed the unchanged component comparison budget abs(delta)<=1e-4+2e-4*abs(reference). All eight components checked.
- Independent saved finite differences: 14 components / 28 step pairs passed, max budget ratio 0.4336. Additional saved values: 12 analytic conditions / 24 comparisons against 12 unique converged pairs passed. The completed value calls were reused because their implementation is unchanged.
- Exact polynomial fold: 14 moving-boundary mixed-jet checks, including nonzero radial parameter velocity and velocity slope.
- A test cyclically relabels and independently shifts the same physical arcs by 2pi; reuse decisions remain invariant at four multi-arc panels.
- Additional deterministic seed-20261027 holdout: 20 perturbed geometries x 3 LD coefficients x 2 requested tolerances =120 conditions. Baseline passed110/120; accepted version114/120. No baseline-passing condition regressed. All120 had identical first four primal output fields before/after.
- The six remaining mismatches occur in two low-mass LD geometries and also fail the baseline comparison. They are retained in broad-gate025.json; they were not excluded from the denominator. A mismatch against a strict gradient reference does not by itself establish which result is correct.
- Independent new value finite differences for those two geometries could not certify an answer: all12 requested rtol=2e-12 value calls exhausted1000 refinements, with nonconverged error estimates about 6.8e-4 to8.2e-4. Their stable-looking numerical differences are not accepted references. See fd-broad-failures.json.
- Public gradient reliability/precision flags retain their prior uncertified policy. Finite output and these passes are not universal precision certification.

## Rejected experiments

- Differentiating the accepted primal point rule directly: 24/86 passed. It is too inaccurate for the retained comparison contract.
- Halving the Gaussian fallback order: 80/86 passed. Rejected.
- Real negative-gap pair shared by neighboring positive arcs: local physical original-equation check passed24 models/144 eight-parameter jets, and110 conditions passed; measured large LD became5-8% slower. Not enabled. Its source is retained in real-gap-after/.
- Additional real/complex fold radial velocities: exact transport freedom, but the tested lower-order rules still failed; not enabled.
- Full two-dimensional normal-flow volume prototype: 29/86 passed on the primal nodes. Rejected; a completed per-panel implementation would also have to handle internal radial-cut flux consistently when mixing fallback and volume routes. No correctness/speed claim.
- Reuse gate .05*rtol: original110 passed but the additional120 conditions exposed one new uniform-source regression. Rejected.
- Root-gap-scaled screening did not eliminate that regression. Rejected. The accepted .025 gate has zero newly failing conditions in the added set.

## Reproduction/artifacts

- Accepted CABI: transport-final.so; baseline ../triple_root_pair/critical-end16.so. Hashes in manifest.json.
- Before/after headers, phase.diff, native build/test logs, all raw timings and failed variants retained.
- Matrix: transport-holdout.json, transport-new.json, broad-gate025.json.
- Timing: transport-benchmark*.json; summarized in summary.json.
- Build: TMPDIR=$PWD/evidence/triple_primal_tangent/compiler-tmp cmake --build build-triple-native -j2.
- No commit/push performed.

## Final native verification

Release native build completed with -j2. CTest27/27 passed. Rebuilt public Python API:88 physical gradient components passed independently saved converged value finite differences (maximum comparison-budget ratio0.75290). The native module is build-triple-native/_lcbinint.cpython-310-x86_64-linux-gnu.so. Scope checks found no whitespace errors in the changed tracked source/test paths. All launched calculations were monitored to completion.
