# Triple derivative structural diagnosis and fixes

## Findings and implementation

The preceding kernel patch reduced the price of quad arithmetic but missed route asymmetries. This phase changes the work scheduled, not the requested tolerance. Production maximum_refinements remains 160, and all benchmark requests use atol=0 and rtol=1e-3 or 1e-4.

1. The gradient frontier unconditionally re-solved and re-proved every certified radial event in software quad. A standalone diagnostic of that stage cost about 1.0–1.5 ms for the original regular/contact/large fixtures (event.log; illustrative stage measurement, not paired timing). At loose requests, it now first reuses binary64 physical Newton and accepts only a fresh unique interval proof inside the original certified box, contracted to 128 epsilon scale. Only unresolved events use the original quad solve/proof, warm-started from the retained valid proposal. Strict requests retain the incumbent quad path. Precision counters distinguish the two routes.
2. Uniform gradients bypassed the isolated-component weighted radial rule already used by values. The material endpoint-motion path now supports that rule, including weight scaling of derivative samples and the map-Jacobian derivative. LD retains the incumbent map: applying the weighted rule indiscriminately was slower in exploratory ablations.
3. LD gradient error estimates previously added absolute component errors before projecting onto the actual returned profile. The controller now estimates the normalized derivative of (1-u)*F0+u*Fh, including the rho area correction and material-map Jacobian, on the same sampled nodes. The independent interpolation-detail floor and nested-difference safety factor remain. Inner angular errors retain nonnegative profile weights. This avoids chasing errors in a component combination that is not the returned observable.
4. A close angular root pair elsewhere on the circle used to promote every arc. The close-root condition is now local to each endpoint and its neighboring roots. Arcs incident on a close pair retain the existing promotion and local fallback.

Binary references: tangent/adaptive_radial.hpp estimates error on already assembled observable channels (channel_value, roughly lines 630–780), with per-channel tolerances and preserved nested samples. Triple now applies the same principle rather than controlling unrelated uniform/LD derivative sums. This does not invoke historical D14 as the triple production route.

## Final matched point-integrator timings

C++ prepared support plus full integration, all eight canonical derivatives. Python dispatch/frame/result construction, imports and object creation are excluded. CPU0 pinned; one warm paired query followed by eight paired nearby-source queries per condition; old/new order alternates. Speedup is median of paired ratios, not ratio of the separate timing medians. Baseline is the immediately preceding accepted local implementation. No VBM timing claim is made in this phase.

| Case | rtol | limb | Before ms | After ms | Paired speedup |
|---|---:|---:|---:|---:|---:|
| regular | 0.001 | 0 | 3.030 | 0.516 | 5.903x |
| regular | 0.001 | 0.5 | 7.774 | 5.986 | 1.313x |
| regular | 0.0001 | 0 | 3.070 | 0.596 | 5.257x |
| regular | 0.0001 | 0.5 | 6.921 | 6.031 | 1.118x |
| contact | 0.001 | 0 | 4.060 | 3.262 | 1.283x |
| contact | 0.001 | 0.5 | 20.240 | 16.536 | 1.225x |
| contact | 0.0001 | 0 | 4.841 | 4.685 | 1.053x |
| contact | 0.0001 | 0.5 | 31.658 | 27.225 | 1.233x |
| large | 0.001 | 0 | 4.738 | 3.497 | 1.390x |
| large | 0.001 | 0.5 | 109.530 | 84.053 | 1.166x |
| large | 0.0001 | 0 | 5.641 | 5.246 | 1.090x |
| large | 0.0001 | 0.5 | 170.599 | 94.414 | 1.695x |
| far | 0.001 | 0 | 3.457 | 0.792 | 4.442x |
| far | 0.001 | 0.5 | 10.511 | 8.570 | 1.224x |
| far | 0.0001 | 0 | 4.298 | 1.100 | 3.919x |
| far | 0.0001 | 0.5 | 11.960 | 11.098 | 1.077x |

All paired outputs converge with complete support and reliable gradients; all eight derivatives and values agree with baseline within unchanged combined reported-error checks. Error estimates remain estimates, not precision certificates.

## Numerical checks

- 21 CTest cases pass. New checks cover 16 weighted moving-panel finite differences, unchanged derivative values under profile projection, and overlap/nesting of double versus forced-quad event enclosures.
- 144 canonical finite differences use an independent tighter value-only integral and two step sizes.
- 40 public-parameter finite differences pass across both parameter conventions.
- 288 additional checks compare the actual rtol=1e-3/1e-4 gradient routes to those same independent finite-difference references, including the previously difficult nearby large/LD point. These reuse the 144 finite-difference reference values; they are not 288 newly independent references.
- 64 baseline gradient cases pass.
- 128 value-only source queries preserve flux, estimated error, convergence, and work counts bitwise.
- git diff --check passes. Final source/native/library hashes are in provenance.json; incremental.diff covers only this phase, and source.diff also includes earlier pending changes.

## Remaining performance gap

The final public point API was also measured with value and gradient at identical sources (direct-after.json; Python overhead included). Gradient/value ratios span 3.01x to 79.35x; 0/16 satisfy the requested <=1.3x goal. This is still a substantial unresolved gap, especially for LD. These ratios are current measurements, not speedup comparisons against the earlier differently loaded host run.

Remaining LD work: narrow/near-fold angular arcs still use quad gradient samples; derivative-controlled radial/angular refinement can require far more samples than the value route. The relative-only rho derivative also constrains a small finite-source correction, while flux tolerance constrains the much larger total magnification. The true cost split must stay visible; this phase does not claim the remaining factor is intrinsic or that the 1.3x goal is achieved.

Exploratory local-only refinement and weighted-LD variants were not adopted. Their diagnostic logs and libraries are retained; intermediate ctest-intermediate.log records a test executable being relinked during an early run (BAD_COMMAND), followed by the completed final ctest.log with all 21 passing. Final claims use only comparison.json, direct-after.json, final checks and final provenance.

No commit or push in this phase.
