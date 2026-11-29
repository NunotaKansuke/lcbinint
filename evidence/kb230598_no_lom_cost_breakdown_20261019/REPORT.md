# KB230598 LD cost breakdown

Existing no-LOM, parallax-retained inputs; same CPU affinity and float64 imports as the frozen comparison. No solver changes. `probe.py` runs all 18 datasets; each diagnostic function is JIT compiled and warmed before nine synchronized timing repetitions. Times below are medians in milliseconds. Diagnostic kernels return route/status arrays in addition to values, so their timing is supplementary, not a replacement for the original public-API comparison.

Across 77,843 epochs, lcbinint selects full integration for 139 (0.179%); autodiff-vbm selects finite-source integration for 2,258 (2.901%). The remaining lcbinint rows use point/approximation routes, and the remaining autodiff-vbm rows use its point route. Counts describe the two implementations' different selectors, not equal accuracy certification.

MOA_R has 48,116 rows: only 10 lcbinint integral rows and 160 autodiff-vbm finite rows. Full diagnostic kernel: lcbinint 113.55 ms, autodiff-vbm 43.46 ms. Restricting both default kernels to the same union of their integral-selected rows (160 rows): lcbinint 5.92 ms, autodiff-vbm 10.98 ms. This subset still retains each implementation's selector; it is not a forced-integral microbenchmark. Geometry alone is 1.52 ms. Thus the full-series result can reverse the near-event subset advantage, and parallax geometry does not explain the main difference.

KMTA02_I: 2,735 rows, 13 lcbinint integral / 134 autodiff-vbm finite rows. Full kernels 9.01 / 9.87 ms; union subset 4.68 / 6.98 ms; geometry 0.064 ms.

The frozen public-API campaign also found median paired LD/uniform factors of 1.004 for lcbinint and 1.160 for autodiff-vbm. LD adds little cost to lcbinint here, but this cannot remove the time spent processing the many nonintegrated rows. Dataset-wise aggregate parity hides considerable variation between bands/cadences. The evidence points to fast-route costs and workload composition limiting overall speedup. Exact attribution among root solving, selector computation, and fixed per-call overhead requires further profiling; it has not been measured separately here.

Raw counts and timings: results.json. First attempt required expanding scalar separation for the diagnostic autodiff-vbm API; the saved probe contains that correction. This is a performance diagnosis, not an independent numerical accuracy validation.
