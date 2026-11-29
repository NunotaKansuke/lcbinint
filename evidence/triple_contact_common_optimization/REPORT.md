# Shared contact-integration optimization

Scope: naturally routed finite-source triple integrals. No point/hex routing changes. Relative tolerance 1e-3/1e-4, absolute tolerance zero, U and linear LD u=.5. One lens geometry, twelve source disks, 48 conditions; the preceding route audit confirmed all select Cartesian finite-source integration. CPU0, separate prepared state per engine/condition, rotating/reversing order, four untimed calls and eight timed identical-point repeats. Geometry construction excluded; source support and integration included. This is not light-curve throughput.

Changes: (1) For integrations whose support required resultant event isolation, amortize the certified point-sign polynomial after eight continued radii instead of 64. Retain 64 on smooth component support: an unconditional early-build trial regressed smooth uniform timings and was rejected. Signs still carry error balls and ambiguous cases retain the physical interval/quad fallback. (2) Accumulate each resultant polynomial-convolution coefficient as a short dot product, with a combined bound on input uncertainty, centre rounding and underflow. This removes per-operation ball-radius inflation without changing the requested tolerance or event inclusion criteria.

The uninstrumented paired benchmark is the performance evidence. The separate gprof diagnostic uses a moving source around the contact fixture and identifies resultant coefficient formation and boundary continuation as substantial costs; its percentages are instrumented samples, not precise native stage fractions.

| source | rtol | before ms | after ms | Singlepoly ms | Multipoly ms | Nopoly ms | paired reduction | wins vs Singlepoly |
|---|---|---|---|---|---|---|---|---|
| U | 0.001 | 0.8189 | 0.7135 | 0.5020 | 0.6378 | 1.4856 | 11.2% | 0/12 |
| U | 0.0001 | 0.9902 | 0.9066 | 0.9044 | 1.2009 | 2.8257 | 9.3% | 6/12 |
| LD | 0.001 | 1.1663 | 1.0486 | 9.6903 | 12.5515 | 28.1874 | 7.9% | 12/12 |
| LD | 0.0001 | 1.6006 | 1.5103 | 44.0920 | 59.1137 | 137.6320 | 6.9% | 12/12 |

Times are medians across the twelve point medians. Reduction uses the geometric mean of paired per-point speedups, so it need not equal the ratio of the table medians. VBM uses direct MultiMag/MultiMagDark, explicit method selection, Tol=0, RelTol=requested, a1=u, a2=0 and linear profile. Same-source prepared states are independent. Initial and intermediate trials are retained separately.

Accuracy differences above requested tolerance or native convergence failures: 0. All raw timed samples are retained. References reuse the preceding audit's independent algebraic and three VBM computations at 1e-6/1e-7, plus converged supplemental native references for the two budget-limited cases. Tight algebraic/VBM disagreement reaches 9.12e-6; do not interpret this as a 1e-7 accuracy certificate. Gradient accuracy/overhead is not certified by this value benchmark.

Validation: related resultant, event, angular topology, integral, prepared-support and smooth-gradient tests are rebuilt and run; the resultant test includes exact rational reference coefficients and 2,000 random convolution cases with binary128 endpoint checks. See tests-final.log. Final easy-case regressions and all source hashes are retained in checks.json/provenance.json.

Remaining: uniform rtol1e-3 still trails Singlepoly. Other lens geometries, finer contact/cusp sweeps and gradient-cost optimization remain outside this bounded performance claim. No commit or push performed.
