# Triple strict gradients and explicit value-mesh policy

## Result and contracts

The point API now accepts `gradient_policy="strict"` (unchanged default) and explicit `"value_mesh"`. Strict controls flux and all 8 canonical derivative estimates. Value-mesh controls flux alone and returns finite derivatives with `gradient_valid=true`, `gradient_reliable=false`, `gradient_precision_checked=false`, and infinite derivative error estimates. LightCurve keeps strict behavior. Value-only executes no derivative sampling; 128 old/new value and work-count comparisons are bitwise identical.

Binary production `fused_gradient.hpp` explicitly states that value tolerances select its mesh and derivative precision is unchecked; `fused_gradient.cpp` enables `fused_value_mesh`. Earlier binary/triple overhead comparisons mixed this contract with triple all-derivative convergence. Matching the policy does not itself guarantee equally accurate gradients or equal mesh nodes.

For complete caustic-free full-source image disks, the new normalized source-disk rule reuses the existing disjoint IFT component proof. Point magnification and 7 implicit derivatives share inverse/shear/Hessian quantities; rho uses paired source offsets, avoiding area-normalization cancellation. Product weights integrate the brightness measure exactly for low-degree radial polynomials. Radial/angular refinement retains nested point samples. Failure retains the original support plan and radial fallback; failed disk samples are counted but are not reused as radial samples. Value-mesh skips derivative interpolation/error ledgers and derivative-driven refinement in the radial fallback. No new unconditional quad route was added.

## Matched timings

CPU0, one thread, 1 warm query + 8 nearby queries per condition. Lens preparation reused; each timed C ABI call includes complete per-source support plus direct integral. No LightCurve or point/hex shortcut. Modes alternate order. CPU uses `time.thread_time`; wall uses `perf_counter`. Values below are separate medians in ms, not median paired speedups. No VBM speed claim in this phase. Scheduling jitter makes some wall medians much larger; retain all observations.

| Case | rtol | limb | Value CPU | Old strict CPU | Strict CPU | Value mesh CPU | Value mesh/value | Value wall | Strict wall | Value mesh wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| regular | 0.001 | 0 | 0.114 | 0.515 | 0.503 | 0.168 | 1.47x | 0.114 | 0.506 | 0.166 |
| regular | 0.001 | 0.5 | 0.128 | 5.910 | 0.639 | 0.190 | 1.48x | 0.127 | 0.640 | 0.189 |
| regular | 0.0001 | 0 | 0.137 | 0.652 | 0.610 | 0.346 | 2.52x | 0.143 | 0.613 | 0.351 |
| regular | 0.0001 | 0.5 | 0.168 | 7.254 | 1.364 | 0.407 | 2.42x | 0.167 | 1.368 | 0.410 |
| contact | 0.001 | 0 | 1.031 | 3.402 | 3.299 | 2.408 | 2.34x | 1.088 | 3.390 | 11.994 |
| contact | 0.001 | 0.5 | 1.125 | 17.229 | 16.976 | 2.778 | 2.47x | 1.128 | 62.322 | 3.299 |
| contact | 0.0001 | 0 | 1.189 | 4.684 | 4.590 | 3.424 | 2.88x | 1.193 | 4.610 | 3.529 |
| contact | 0.0001 | 0.5 | 1.585 | 27.967 | 27.522 | 4.309 | 2.72x | 1.590 | 27.664 | 4.329 |
| large | 0.001 | 0 | 1.190 | 3.356 | 3.211 | 1.967 | 1.65x | 1.196 | 3.225 | 1.975 |
| large | 0.001 | 0.5 | 1.593 | 84.955 | 84.062 | 3.291 | 2.07x | 1.600 | 84.457 | 3.307 |
| large | 0.0001 | 0 | 1.501 | 5.088 | 5.190 | 3.526 | 2.35x | 1.507 | 5.213 | 3.540 |
| large | 0.0001 | 0.5 | 2.639 | 91.179 | 93.256 | 13.044 | 4.94x | 2.829 | 93.912 | 13.137 |
| far | 0.001 | 0 | 0.053 | 0.781 | 0.778 | 0.157 | 2.95x | 0.053 | 0.783 | 0.157 |
| far | 0.001 | 0.5 | 0.058 | 8.695 | 0.619 | 0.161 | 2.80x | 0.057 | 0.625 | 0.163 |
| far | 0.0001 | 0 | 0.078 | 1.094 | 1.084 | 0.161 | 2.06x | 0.077 | 1.091 | 0.161 |
| far | 0.0001 | 0.5 | 0.082 | 11.052 | 0.614 | 0.158 | 1.93x | 0.081 | 0.620 | 0.158 |

Regular/far LD strict CPU improvement ranges about 5.3–18.0x on this matrix. Strict contact/large retain the radial route and show no material improvement. Value-mesh remains above 1.3x value-only in all 16 conditions: this target is not achieved. Large LD at 1e-4 is still about 4.9x value-only.

## Accuracy and limitations

- 22/22 CTest cases pass, including normalized product-weight moments, independent strict radial/source-disk agreement, retained-node reuse, and stale proof rejection.
- Public API tests pass strict default, explicit policy metadata, flux agreement, value-only isolation and invalid-policy rejection.
- Public LightCurve parameterization checks also pass 40 finite-difference comparisons (10 derivatives, two steps, VBM and lcbinint conventions).
- 64 previous-baseline strict gradient comparisons pass combined error estimates.
- 128 value-only old/new comparisons are bitwise identical in values, errors and work counts.
- 288 strict comparisons at actual rtol=1e-3/1e-4 pass derivative estimated error plus the existing FD diagnostic allowance (1e-4 + 2e-4 abs(FD)). Reference flux finite differences use two step sizes, full support and quad-refined event centers at atol=1e-10/rtol=1e-9; saved 144 reference results from the preceding validated phase are reused.
- Value-mesh is intentionally not derivative precision checked. All 288 outputs are finite, but 112 exceed that tight FD diagnostic. This is a measured limitation, not omitted failures.

| Value-mesh case | FD comparisons | Outside tight diagnostic | Max relative discrepancy | Max absolute discrepancy |
|---|---:|---:|---:|---:|
| regular | 64 | 0 | 0.000286185 | 1.80982e-05 |
| far | 64 | 0 | 9.66165e-06 | 2.2821e-09 |
| contact | 64 | 22 | 0.0079182 | 0.00959378 |
| large | 64 | 64 | 1.02691 | 0.297978 |
| large_nearby | 32 | 26 | 1.6802 | 0.19099 |

For example, large uniform Y derivative at rtol=1e-3 is +0.00551 on the value mesh versus FD approximately -0.20459. A nearby large LD by derivative is 0.01853 versus FD 0.00691. Finite/valid must not be interpreted as accurate. Regular/far pass the tighter diagnostic in this sample; no universal accuracy claim follows.

## Reproduction and pending work

Run `cmake --build build-triple-native -j2`, then the targeted CTest suite and `tests/triple_algebraic/test_public.py --build build-triple-native`. C ABI build command is recorded in `provenance.json`; scripts in this directory reproduce timings, baseline parity and FD diagnostics. Inspect raw JSON and logs. The prototype factorized sextic kernel in the preceding exploration passed point checks but was slower, so was not adopted.

The remaining cost differs by domain: regular/far use at least 24 source nodes (4 images each) and point image proof/derivative work, whereas the existing value-only route has much smaller setup cost; contact/large retain expensive angular endpoint kernels and more complete support. Optimizing the shared kernels and endpoint derivative representation without relying on unchecked coarse derivatives is the next target. The 30% overhead goal remains open. No commit or push was made.
