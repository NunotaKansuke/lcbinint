# Triple tangent integration with retained radial samples

The new path reduces gradient-call time, but the target of at most 30% added cost over values is **not met**. This phase changes the integration method rather than only reducing a fixed Gaussian order. Values alone still run no tangent kernels. Default derivatives remain finite/usable candidates, not individually precision-certified results.

## Implementation

A converged primal already owns radial samples and angular roots. A confluent Hermite rule now integrates a function and its radial slope at those existing radii. For n retained cosine nodes it reproduces polynomials through degree 2n-1; unweighted panels use Legendre moments, and fold-weighted panels use second-kind Chebyshev moments. Parameter/spatial mixed jets are analytic, with independent finite-difference checks.

The reuse gate checks the interpolated boundary against the original lens equation at eight independent radial witnesses. LD additionally checks the interpolated **square-root intensity**, including the full-circle case and its angular seam. These are spatial/value checks with a fixed 1e-6 geometric threshold. No estimated parameter-derivative error selects or refines the mesh. Interpolation witnesses are practical guards, not a rigorous uniform error enclosure.

An accepted panel bypasses complex-event search and the creation/polishing of new Gaussian radii. A rejected panel alone uses the incumbent material/Gaussian/hyperbolic replay; all accepted primal samples, support proofs and coefficient caches remain retained. Partial speculative tangent sums of a rejected panel are not reused. This is a remaining opportunity for finer local repair.

At retained radii the LD kernel uses the fixed-angle shape derivative of sqrt(phi), whose endpoint weight is first-kind rather than second-kind. The angular boundary flux itself vanishes. Angular transport supplies the radial derivative of that density without differentiating the numerical chart. Regular LD arcs use the odd nodes of a canonical level of at least 5 (16 first-kind nodes); this shares the dyadic node family, **not necessarily all already evaluated primal angular samples**. Positive-minimum chart geometry is shared with the incumbent replay.

Endpoint mixed jets are evaluated once, avoiding a separate parameter-jet evaluation followed by the mixed jet. A retained endpoint satisfying the incumbent Newton stopping criterion and roundoff guard skips spatial repolishing. Ordinary arithmetic is double; a Hermite sample requiring unavailable promoted mixed arithmetic falls back to the incumbent panel route, whose endpoint/sample quad repairs remain local.

For a uniform band proved to cover a full angular circle, area density is exactly 2*pi*R. Both value-only and tangent paths integrate its annular area analytically; the tangent uses boundary motion. This removes radius samples for that subdomain and retains a floating-point rounding estimate. Global event-radius uncertainty accounting is unchanged. It is an image-domain subintegral, not a source-disk/hexadecapole shortcut.

## Matched point-integrator timing

The baseline is the preceding accepted `triple_gradient_retained_nodes/carried-anchor.so`, using the same value-only error policy. Both before/after gradients are checked against saved converged physical finite differences **on every timed call**. Canonical geometry is recorded in each raw JSON. The two disks are:

- contact: X=.1, Y=.15, rho=.15;
- large_contact: X=.1258549239677236, Y=.06379371886791989, rho=.3.

Both use lenses [0,1,-.4+.6i], masses [.72,.20,.08], uniform or linear LD=.5, atol=0, rtol=1e-3/1e-4. Timing includes prepared support-plan access and integration, excluding compilation, imports and I/O. Each route has its own prepared state; CPU 0, thread CPU time, four warm calls and 24 rotated/reversed measured calls, three repetitions. Table/cache cold initialization is excluded. Clock frequency is uncontrolled. Ratios are medians of the three paired ratios; absolute times are medians of three run medians.

| case | limb | rtol | value ms | before gradient ms | after gradient ms | time reduction | added cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| contact | 0.0 | 0.001 | 0.652 | 1.545 | 1.353 | 12.8% | +107.6% |
| contact | 0.0 | 0.0001 | 0.782 | 1.699 | 1.168 | 31.2% | +50.0% |
| contact | 0.5 | 0.001 | 0.787 | 3.993 | 3.706 | 7.2% | +370.9% |
| contact | 0.5 | 0.0001 | 0.975 | 4.018 | 3.432 | 16.3% | +258.7% |
| large_contact | 0.0 | 0.001 | 0.732 | 2.242 | 1.766 | 21.0% | +141.0% |
| large_contact | 0.0 | 0.0001 | 0.853 | 2.345 | 1.567 | 33.0% | +82.3% |
| large_contact | 0.5 | 0.001 | 1.083 | 7.389 | 6.716 | 10.3% | +505.7% |
| large_contact | 0.5 | 0.0001 | 1.753 | 8.150 | 7.056 | 13.4% | +302.4% |

The value route is approximately unchanged on these two disks; the analytic full-annulus improvement applies only where that subdomain occurs. Work counts and reuse counts are in `work-accepted.json`. They count parameter jets and selected topology operations, not total CPU attribution. LD still creates angular tangent samples and retains Gaussian replay on geometrically unresolved panels. Those costs, plus localizing the remaining panel fallback, are the next main opportunities.

The paired harness uses a new ELF namespace for each DSO to prevent GNU-unique quadrature table sharing. Standalone-vs-isolated validation matches parameter-work counts and flags, with numerical deltas <=2.24e-14. The baseline has one borderline quad sample differing between namespaces; it is explicitly recorded in `loader-check.json`, not interpreted as a meaningful fallback-rate change. Only `benchmark-accepted-1/2/3.json` support the final timing table; earlier files concern exploratory candidates.

## Correctness and limits

- Existing 86 conditions / 688 canonical derivatives against independently converged prior strict references: all pass unchanged abs(delta) <= 1e-4 + 2e-4*abs(reference). Maximum budget ratio: 0.912793. Value relative-error/requested-tolerance ratio is at most 0.525375.
- Six new perturbed caustic-contact geometries, U/LD=.5 and both tolerances: 24 more conditions / 192 components pass. Maximum gradient budget ratio: 0.654478. The previous accepted baseline exceeds the same reference criterion once (fixture 4, LD=.5, rtol=1e-3, ratio 1.03176); that discrepancy is retained, not excluded from validation.
- Four previously difficult geometries: 14 selected components / 28 saved, independently converged value FD step pairs pass. Those previous-version values target the same flux; the uniform full-annulus value implementation has changed, so they are not described as unchanged-code FD pairs.
- New current-phase value computations at a perturbed low-mass contact: six components and 12 unique two-step FD pairs, checked against analytic gradients at both requested tolerances (12 analytic conditions / 24 comparisons). Raw plus/minus outputs, convergence/support flags and steps are retained in `fresh-fd.json`; final reevaluation is `fresh-fd-accepted.json`. Value code is identical between that in-phase value kernel and the final density/endpoint cleanup.
- Current native direct point API: all 88 physical-gradient comparisons pass. Package/extension origin is asserted to be this checkout's build.
- Native CTest: **23/23 pass**. New tests check all Hermite polynomial moments, the interpolation witnesses, analytic mixed jets against two-step independent geometry differences, pointwise transported LD densities, resolved non-charted integrated transport, and zero-sample exact uniform-annulus value/tangent paths.

The tangent's radius normalization still uses the tangent quadrature's own flux; substituting the looser requested primal flux would inject a spurious 2*delta(mu)/rho term. Returned magnifications still obey the requested value tolerance. Gradient validity/precision metadata remains unchanged: finite complete-support output does not certify each derivative's error.

## Negative experiments retained

- A low-order first-kind angular rule without the new reuse guards passes only 58/86.
- Unguarded uniform Hermite reuse passes 81/86; boundary-residual checking is necessary.
- LD Hermite without intensity checking passes 78/86. Checking phi alone passes 83/86; checking sqrt(phi) and full-circle intensity is necessary.
- A uniformly tighter boundary gate did not cure the remaining LD weighting issue. The accepted fixed-angle/first-kind formulation passes all 86 and the new holdout.

An attempted integrated spatial-derivative unit also differentiated the error of a finite-order moving angular chart. At the low-mass fixture, R=.9, the incumbent chart has flux 3.53015200377 versus an independently refined 3.53018307957; its intermediate radial flux derivative is 53.7504 versus a converged value FD near 53.784284. This local intermediate quantity is not individually certified. `diagnose_transport.log` preserves the independent value step study. Transport calculus is therefore checked pointwise against the independent geometry evaluator, and on resolved non-charted integration rules; all charted whole-integrator conditions remain in the 110-condition campaign. No acceptance thresholds were relaxed. A coarse 1e-5 spatial FD step near a fold was also refined to 3e-6/1e-6 after its truncation error was observed; the original failed logs are retained.

## Reproduction and provenance

From the checkout in `provenance.json`, compile with its command and run:

```
python evidence/triple_gradient_hermite_reuse/check_saved.py final.so RESULT.json
python evidence/triple_gradient_hermite_reuse/new_holdout.py final.so RESULT.json
python evidence/triple_gradient_hermite_reuse/paired.py final.so RESULT.json
python evidence/triple_gradient_hermite_reuse/work_breakdown.py final.so RESULT.json
```

Use the myenv Python for native API checks. Native build: `TMPDIR=$PWD/evidence/triple_gradient_hermite_reuse/compiler-tmp cmake --build build-triple-native -j2`; tests: `ctest --test-dir build-triple-native -R '^triple_' --output-on-failure`. The FD/reference sources live in the preceding evidence directories named in the scripts.

`implementation.diff` compares only this phase with its saved dirty baseline. `accepted-source`, source/native/kernel hashes, raw timings, intermediate failures and `SHA256SUMS` are retained. Unrelated dirty work is preserved. No commit or push was made.
