# Triple public lightcurve API benchmark

Fresh subprocess per engine and condition; CPU0 single thread, thread CPU milliseconds. Python imports excluded. Constructor and first API separately timed. Seven API calls, first cold, second warmup, final five warm samples. Same full arrays, absolute tolerance zero, relative tolerance 1e-3/1e-4, linear LD0/.5. Public LightCurve.info diagnostics enabled; VBM TripleLightCurve. Changed s=1.0001 timed after warm. No forced integrator routes.

Times below are milliseconds per complete lightcurve, not per epoch. VBM columns are values only. lcbinint gradient columns include 10 physical lightcurve parameter derivatives. Every engine/condition runs in a fresh subprocess, so the first API call does not inherit another engine's thread-local caches. Imports are excluded. Constructors are separately recorded; cold total is constructor plus first API. No native source changes were made.

| track | N | LD | rtol | SinglePoly warm | MultiPoly warm | NoPoly warm | value warm | gradient warm | value cold total | gradient cold total | value routes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
|contact|33|0.0|0.001|16.77|22.06|52.37|26.47|32.20|29.31|34.58|{'7': 33}|
|contact|33|0.0|0.0001|31.29|41.03|97.97|31.81|33.53|34.48|35.85|{'7': 33}|
|contact|33|0.5|0.001|215.50|285.00|675.48|29.23|40.68|31.86|43.18|{'7': 33}|
|contact|33|0.5|0.0001|894.23|1178.91|2813.50|45.49|42.76|48.33|45.20|{'7': 33}|
|contact|129|0.0|0.001|65.47|85.86|204.21|101.87|126.32|104.53|128.82|{'7': 129}|
|contact|129|0.0|0.0001|122.60|160.84|384.26|123.04|131.43|126.24|133.84|{'7': 129}|
|contact|129|0.5|0.001|843.62|1115.00|2649.99|110.49|160.56|113.19|163.00|{'7': 129}|
|contact|129|0.5|0.0001|3508.21|4630.96|11060.05|170.64|169.67|174.41|171.87|{'7': 129}|
|large|33|0.0|0.001|14.23|18.70|45.31|19.76|33.15|22.19|35.33|{'7': 33}|
|large|33|0.0|0.0001|27.37|35.79|86.68|25.36|34.99|27.85|37.22|{'7': 33}|
|large|33|0.5|0.001|306.64|405.05|956.16|36.65|59.13|39.35|61.62|{'7': 33}|
|large|33|0.5|0.0001|1364.46|1797.94|4256.85|66.05|70.01|69.46|72.24|{'7': 33}|
|large|129|0.0|0.001|55.37|72.59|176.09|75.82|126.53|78.17|132.73|{'7': 129}|
|large|129|0.0|0.0001|106.90|140.33|346.10|100.91|132.78|103.02|137.51|{'7': 129}|
|large|129|0.5|0.001|1232.91|1623.35|3933.50|143.24|225.53|145.96|226.58|{'7': 129}|
|large|129|0.5|0.0001|6972.20|9199.78|21735.77|297.62|265.70|317.53|270.46|{'7': 129}|
|mixed|33|0.0|0.001|5.10|6.99|19.09|8.70|11.39|12.66|15.23|{'7': 33}|
|mixed|33|0.0|0.0001|9.13|12.56|33.18|9.06|11.63|12.90|15.46|{'7': 33}|
|mixed|33|0.5|0.001|24.05|32.40|78.94|9.00|16.95|12.81|20.76|{'7': 33}|
|mixed|33|0.5|0.0001|100.21|138.09|332.83|9.66|17.31|13.64|21.18|{'7': 33}|
|mixed|129|0.0|0.001|19.62|27.01|69.87|30.96|40.05|37.04|46.04|{'7': 129}|
|mixed|129|0.0|0.0001|35.64|49.07|125.82|33.76|40.90|40.11|46.84|{'7': 129}|
|mixed|129|0.5|0.001|96.45|132.80|320.11|32.04|59.75|38.20|65.77|{'7': 129}|
|mixed|129|0.5|0.0001|417.76|576.29|1389.19|37.84|60.83|44.19|66.87|{'7': 129}|

## Checks

Completed conditions: 24; process failures: 0.

Each physical track uses lenses (0, 1, -0.4+0.6i), normalized masses (0.72, 0.20, 0.08), and y=0.15. Public VBM coordinates shift the first lens to -0.2/0.92. The epochs and parameter convention are identical between libraries. contact: x=.04..16, rho=.075; large: x=-.1..35, rho=.3; mixed: x=-.5..1.1, rho=.03. N=33/129 uniformly spaced epochs. Relative tolerances 1e-3/1e-4; absolute tolerance zero; LD is linear coefficient0/.5.

Both current lcbinint triple algebraic value and gradient APIs integrate every positive-radius epoch (method7); the algebraic_auto name does not connect the ordinary caustic/point/hex router. The measured paths do not perform the standard caustic-polyline construction. This is an API integration baseline, not the requested fully routed caustic-inclusive pipeline comparison. VBM TripleLightCurve calls SetLensGeometry and MultiMag2 normally; with Tol=0 its corrquad<Tol point gate cannot pass. This relative-only contract is intentionally kept from previous tests and is not VBM default Tol.

Cold versus warm differences are total API differences, not a standalone measurement of caustic construction cost. A changed geometry call uses s=1.0001 for all engines. Those times are single samples; no speedup confidence interval is claimed. Imports, compilation and I/O are outside timing. CPU frequency and unrelated load are uncontrolled; engine ordering is fixed and processes sequential.

Value discrepancies are cross-engine diagnostics, not an independent truth certificate. Invalid/nonconverged cases are retained in summary.json. Gradients were checked for finite output and diagnostic flags only in this campaign; no new finite-difference accuracy certification.
