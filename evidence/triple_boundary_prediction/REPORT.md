# Boundary polynomial evaluation optimization

Scope: same naturally routed triple finite-source matrix as the preceding benchmark: twelve physical source disks, U/linear LD u=.5, rtol1e-3/1e-4 and atol0, 48 conditions, CPU0, separate prepared states. The baseline is the preceding accepted common-contact optimization, not the older natural-routing baseline. Four untimed and eight timed identical-point calls, rotating/reversing engine order. Geometry construction excluded; per-source preparation and integration included. No compiler active during final timings.

Accepted change: one bounded Horner kernel for both radial coefficient evaluation (degree at most eight) and angular sign proof (degree six). It retains the coefficient input uncertainty, a forward rounding-error bound and underflow padding, rather than reconstructing an error ball after each scalar operation. Unresolved signs still use existing physical interval and local quad fallbacks. Requested tolerance, refinement controller, point/hex routing, source-disk dispatch and derivative formulas are unchanged.

For exact coordinate x and coefficient balls, let M=sum(abs(a_i)*abs(x)^i) and E=sum(error_i*abs(x)^i). The centre Horner error is bounded by gamma_(2n)*M. The implemented (2n+4)*epsilon bound and 1+256*epsilon inflation cover the centre error and rounding in the positive M/E recurrences for n<=8 at the supported scalar precisions. See point_polynomial.hpp and the promoted-interval tests.

| source | rtol | before ms | after ms | Singlepoly ms | Multipoly ms | Nopoly ms | paired reduction | wins vs Singlepoly |
|---|---|---|---|---|---|---|---|---|
| U | 0.001 | 0.9332 | 0.8829 | 0.6897 | 0.8772 | 2.1329 | 6.2% | 1/12 |
| U | 0.0001 | 1.1365 | 1.0618 | 1.2387 | 1.6058 | 3.7548 | 9.4% | 7/12 |
| LD | 0.001 | 1.5096 | 1.4009 | 12.7987 | 16.8877 | 39.6295 | 7.6% | 12/12 |
| LD | 0.0001 | 2.1241 | 2.0389 | 58.4779 | 77.0522 | 181.1378 | 7.0% | 12/12 |

Times are medians across the twelve point medians. Reduction uses the geometric mean of paired per-point speedups, so it need not equal the ratio of the table medians. VBM uses direct MultiMag/MultiMagDark, explicit method selection, Tol=0, RelTol=requested, a1=u, a2=0 and linear profile. Same-source prepared states are independent. Initial and intermediate trials are retained separately.

Accuracy differences above requested tolerance or native convergence failures: 0. All raw timed samples are retained. References reuse the preceding audit's independent algebraic and three VBM computations at 1e-6/1e-7, plus converged supplemental native references for the two budget-limited cases. Tight algebraic/VBM disagreement reaches 9.12e-6; do not interpret this as a 1e-7 accuracy certificate. Gradient accuracy/overhead is not certified by this value benchmark.

Validation: seven relevant targets rebuilt and passed: point signs, angular topology, events, integral, exact resultant coefficients, prepared support and smooth gradients. The point-sign test adds 2,000 random uncertain polynomials at each of binary64 and hardware extended precision, compared against promoted interval Horner evaluation, in addition to existing physical near-root sign checks. Final easy-case observations and hashes are retained. This benchmark does not certify gradient accuracy or marginal gradient overhead.

Rejected trials are retained: two-radius Newton prediction; polynomial Newton proposals; source-basis dot products; binomial lookup; a whole-unit-circle sign bound; coarse primal endpoint budgets, including a tighter-centre and conservative-budget variant; and two alternative lens origins. Their pilots did not improve the complete matrix enough to adopt them. Several early trial runs may overlap compilation and are diagnostic only; final-matched.json is the performance evidence. Remaining: uniform rtol1e-3 still trails Singlepoly; global event completeness remains substantial work. No commit or push performed.

Underflow and overflow cases were also added to the promoted-interval Horner test. No source changes from rejected experiments were retained. The final overlay headers match the active production headers byte for byte.
