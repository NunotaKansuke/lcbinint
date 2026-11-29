# Triple derivative replay: mixed arithmetic and angular transport trials

The adopted change is numerical arithmetic reuse, not a major measured speedup. The <=30% derivative added-cost goal remains unmet. No flux/gradient acceptance threshold was relaxed. Value-only execution is unchanged.

## Adopted code

- Cache immutable radius constants for mixed LD angular jets; reuse the same rho-squared reciprocal across all eight components.
- Use g_theta,p = -i R g_R,p rather than constructing a second array of complex parameter derivatives.
- Share inverse-square-root factors in mixed LD density.
- Share the two complex Newton RHS determinant reciprocals, using the existing scaled-division fallback outside normal range.

## Timing

Before: previous accepted Hermite replay kernel. After: final.so. Same direct near-caustic integrator, atol=0, no source-plane/hex shortcuts. Three isolated-ELF paired runs, CPU 0, thread CPU time, 4 warm +24 rotated/reversed samples per route, uncontrollable CPU frequency. The differences below are small enough that a material performance gain is not established. No VBM comparison is made in this phase.

| Case | u | rtol | Value ms | Before gradient ms | After gradient ms | Reduction % | Added % |
|---|---:|---:|---:|---:|---:|---:|---:|
| contact | 0.0 | 0.001 | 0.655 | 1.350 | 1.350 | 0.2 | 104.6 |
| contact | 0.0 | 0.0001 | 0.806 | 1.196 | 1.179 | 1.4 | 46.7 |
| contact | 0.5 | 0.001 | 0.828 | 3.810 | 3.798 | 0.3 | 358.8 |
| contact | 0.5 | 0.0001 | 0.997 | 3.574 | 3.517 | 1.6 | 252.9 |
| large_contact | 0.0 | 0.001 | 0.754 | 1.787 | 1.790 | -0.2 | 137.4 |
| large_contact | 0.0 | 0.0001 | 0.860 | 1.553 | 1.536 | 1.1 | 78.7 |
| large_contact | 0.5 | 0.001 | 1.016 | 6.568 | 6.505 | 0.9 | 540.0 |
| large_contact | 0.5 | 0.0001 | 1.678 | 6.968 | 6.901 | 1.0 | 309.4 |

Columns use medians of three run medians; reduction and added-cost use medians of paired ratios. They need not equal ratios of displayed medians.

## Correctness

110 reference conditions /880 canonical components pass the unchanged abs(delta) <= 1e-4 +2e-4 abs(reference) criterion. Saved independent differences: 14 selected components /28 step pairs; another six components at two requested gradient tolerances /24 comparisons against 12 unique previously converged value pairs. Value implementation is unchanged, so these raw value differences remain applicable. Physical Python comparisons and native CTest are in physical.log and ctest-final.log. The public derivative remains finite/usable output, not an individual precision certificate.

## Rejected experiments

All failures are retained in *-holdout.json / *-new.json and matching logs. In particular, fixture [X,Y,rho,m1,m2,a,bx,by]=[.12,.08,.25,.08,.02,1.25,-.6,.4] and its perturbed low-mass neighbor must not be omitted.

- Transport angular parameter motion with both image endpoints: pointwise radial derivative checks passed, but some integrated gradients failed. The resulting numerator subtraction still lacks a cancellation-free root-pair factorization.
- Ordinary Fejer weights for the transported endpoint integrand: 38/86 pass. Square-root product weights are essential.
- Square-root product rule at the retained 15-node angular order: 86/86 old conditions pass but 1/24 new conditions fails. Hence not adopted.
- Halving the retained angular order: 67/86 old conditions pass. Not adopted.
- Eight nodes in all hyperbolic angular cells: 78/86 old conditions pass. Not adopted.
- Eight nodes only in interior cells: 81/86 old conditions pass. Not adopted.
- Keep the higher order for mixed radial gradients, reduce only first partials: 86/86 old conditions pass but 1/24 new condition fails. Not adopted.
- Add a pole-clearance restriction: all 110 pass, but the three-run timing benefit remains negligible. The extra heuristic was removed from production.
- Transport mixed gradients throughout the hyperbolic chart, including a combined numerator, and separately transport first partials: low-mass contact failures remain. These sources are preserved under transport-overlay and transport-*.hpp; none is in production.

## Next algorithmic problem

Binary tangent/fused_k.hpp solves a single root-pair Jacobian for every parameter RHS and differentiates a deflated angular polynomial. Simply transporting each separately differentiated endpoint does not reproduce that numerical stability. Triple needs the corresponding degree-six mean/squared-separation pair coordinates and a deflated quartic remainder. Keep primal topology proofs, retained roots, and local arithmetic fallback; integrate/differentiate the smooth quotient rather than subtracting independently large phi derivatives near a joining limb. This is a proposed next implementation, not an achieved speedup.

No commits or pushes were performed.
