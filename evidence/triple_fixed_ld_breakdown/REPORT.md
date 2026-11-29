# Fixed preparation and limb-darkening breakdown

Scope: current naturally routed twelve-source-disk triple matrix, U/linear LD u=.5, rtol1e-3/1e-4 and atol0. Stage measurements use separate prepared states, alternating U/LD, four untimed and nine timed same-point calls, CPU0. results.json holds all preparation/integration costs and root, sample, quad and refinement counts. These are warm per-source calls, not light-curve throughput.

Observed: the small rho=.075 cases hit the 256-node projected-event cap and then enter a much more expensive 2D complement proof. A diagnostic cap1024 trial needs only 281-439 projected nodes for three affected centers, reducing 2D box counts. The fourth center already finishes projection in 165 nodes. Medium/large cases do not hit the original cap.

Accepted change: raise the projected-event cap from 256 to 512, always bounded by the caller total event budget. Both projected root counts and physical inclusions retain their proofs; the complementary 2D fallback remains. This avoids a premature switch to the more expensive proof without loosening flux tolerance.

Final paired comparison: baseline is the preceding accepted bounded-Horner implementation. Separate prepared states per engine/condition, CPU0, four untimed and eight timed same-point calls, rotating/reversing method order; no compilation during final measurements. VBM direct MultiMag/MultiMagDark with explicit Singlepoly/Multipoly/Nopoly, Tol=0, RelTol=requested, a1=u, a2=0, linear profile.

| source | rtol | before ms | after ms | Singlepoly ms | Multipoly ms | Nopoly ms | paired reduction | wins vs Singlepoly |
|---|---|---|---|---|---|---|---|---|
| U | 0.001 | 0.7552 | 0.7482 | 0.5461 | 0.7190 | 1.7336 | 6.9% | 0/12 |
| U | 0.0001 | 0.9299 | 0.9163 | 0.9895 | 1.2500 | 2.9670 | 5.2% | 9/12 |
| LD | 0.001 | 0.9845 | 0.9755 | 10.2762 | 13.5155 | 31.6481 | 7.6% | 12/12 |
| LD | 0.0001 | 1.7486 | 1.4783 | 44.7349 | 61.2048 | 141.9351 | 6.5% | 12/12 |

Times are medians across the twelve point medians. Reduction uses the geometric mean of paired per-point speedups, so it need not equal the ratio of the table medians. VBM uses direct MultiMag/MultiMagDark, explicit method selection, Tol=0, RelTol=requested, a1=u, a2=0 and linear profile. Same-source prepared states are independent. Initial and intermediate trials are retained separately.

Accuracy differences above requested tolerance or native convergence failures: 0. All raw timed samples are retained. References reuse the preceding audit's independent algebraic and three VBM computations at 1e-6/1e-7, plus converged supplemental native references for the two budget-limited cases. Tight algebraic/VBM disagreement reaches 9.12e-6; do not interpret this as a 1e-7 accuracy certificate. Gradient accuracy/overhead is not certified by this value benchmark.

Validation: seven related CTest targets pass, including prepared contact support and the existing independent coverage checks. The final paired matrix checks every measured value against all preceding tighter algebraic/VBM references and supplemental converged native references. Requested errors remain unchanged.

Remaining LD work: at rho=.3/rtol1e-4, median preparation costs approximately .24ms for U and LD, while integral costs rise from about1.09ms to3.52ms. LD needs roughly12,759 value samples, with roughly74 promoted samples, and somewhat more radial nodes. Counts alone do not identify the time fraction of promoted arithmetic. Local repair uses a different evaluation/precision policy from the fast regular sample path; sample endpoint uncertainty currently uses the entire circle boundary measure. Localizing error and refinement to the responsible arcs is a code-supported opportunity, not a validated speedup. No LD arithmetic/accuracy policy is changed in this phase. Reducing common preparation can increase the LD/U ratio even when both absolute times improve. No commit or push performed.
