# Triple quad gradient kernel

## Change

Cache promoted fixed-radius geometry in GradientRay. Analytically fold the primary lens into radial value and radial derivative constants. Reuse each secondary inverse and square, use real mass products, and use one sincosq call. The original general evaluator remains the independent quad reference. No topology, precision promotion, quadrature, tolerance, support omission, or refinement policy changes. Value-only instantiates the original ValueRay and executes no new derivative kernel. Existing per-node sample caches are preserved.

Binary reference: tangent/adaptive_epoch.hpp retains same-R nested angular samples and upgrades them in place (around lines 1167, 1245). Triple already retains its sample ledger; this change applies per-radius reuse to the promoted derivative geometry. This is not a port of historical D14 machinery.

## Matched C++ point-integrator comparison

Same source offsets, all eight canonical derivatives, atol=0, CPU0, one worker. Prepared-support construction plus integration are timed; imports, Python dispatch, object construction and reporting are excluded. Separate old/new C ABI libraries, alternating execution order, one warm pair then eight measured nearby pairs per condition. Speedup is median of paired ratios, not ratio of separate medians. No compile or validation worker overlapped these timings.

| Case | rtol | limb | Before ms | After ms | Paired speedup |
|---|---:|---:|---:|---:|---:|
| regular | 0.001 | 0 | 2.203 | 2.083 | 1.063x |
| regular | 0.001 | 0.5 | 7.409 | 6.472 | 1.122x |
| regular | 0.0001 | 0 | 2.810 | 2.629 | 1.073x |
| regular | 0.0001 | 0.5 | 8.637 | 7.502 | 1.159x |
| contact | 0.001 | 0 | 4.083 | 4.108 | 1.032x |
| contact | 0.001 | 0.5 | 21.147 | 17.683 | 1.118x |
| contact | 0.0001 | 0 | 4.635 | 4.465 | 1.028x |
| contact | 0.0001 | 0.5 | 33.886 | 30.236 | 1.136x |
| large | 0.001 | 0 | 4.666 | 4.600 | 1.017x |
| large | 0.001 | 0.5 | 116.468 | 98.701 | 1.155x |
| large | 0.0001 | 0 | 4.781 | 4.592 | 1.038x |
| large | 0.0001 | 0.5 | 167.216 | 139.878 | 1.153x |
| far | 0.001 | 0 | 2.831 | 2.591 | 1.083x |
| far | 0.001 | 0.5 | 11.340 | 9.949 | 1.137x |
| far | 0.0001 | 0 | 3.839 | 3.494 | 1.103x |
| far | 0.0001 | 0.5 | 12.523 | 10.387 | 1.156x |

The sample, derivative, quad-sample, refinement, box and event counts agree for every old/new query, including warmups. All old/new values and derivatives agree within the unchanged combined reported error estimates. These are estimates, not universal accuracy certificates.

## Numerical validation

- 21 CTest cases pass, including moving-panel finite differences and public convergence regression.
- 480 quad-kernel points compare phi, angular derivative, radial derivative and all eight parameter derivatives against the original independent three-lens expression, at relative-plus-absolute threshold 1e-26.
- 144 canonical finite differences pass using tighter value-only reference integrals and two step sizes.
- 40 public parameter finite differences pass (two parameter conventions, two step sizes).
- 64 baseline gradient cases pass.

## Remaining gap

The current public direct API (Python/frame/result construction included) was separately retimed with value and gradient evaluated at identical points. Gradient/value ratios range from 3.64x to 68.48x. 0/16 conditions meet 1.3x. Absolute timings are in direct-after.json; do not compare their ratios directly against the C++ table above.

The remaining algorithmic bottleneck is not removed by this kernel change: close-root arcs still promote all their LD gradient samples, while the value path can omit bounded faint images and use different quadrature routes. A tested root-factor representation with conditioning bounds is needed before reducing quad promotions. Merely disabling the close-root precision gate or loosening gradient tolerances would not meet the numerical contract.

No commit or push in this phase.
