# Triple algebraic backend through the public lightcurve API versus VBM

**Important: the current triple algebraic API bypasses the normal caustic/point/hex router in both modes. These are real API timings, but not a completed caustic-inclusive pipeline comparison.**

Same timing protocol as results.json, but actual default public LightCurve.magnification() with diagnostics disabled. VBM comparisons use the separately recorded original process runs.

All cells are milliseconds per whole curve. lcbinint uses public LightCurve.magnification() with default diagnostics=False. Gradient mode returns 10 parameter derivatives. VBM uses public TripleLightCurve(); all three methods are value only. Constructor+first API is a cold total in a fresh process. Imports and I/O are excluded.

| track | N | LD | rtol | SinglePoly | MultiPoly | NoPoly | value | value+gradient | gradient extra | cold value | cold gradient |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|contact|33|0.0|0.001|16.77|22.06|52.37|26.42|32.19|21.9%|29.41|34.59|
|contact|33|0.0|0.0001|31.29|41.03|97.97|31.77|33.54|5.6%|34.39|35.89|
|contact|33|0.5|0.001|215.50|285.00|675.48|29.25|40.82|39.5%|32.39|43.21|
|contact|33|0.5|0.0001|894.23|1178.91|2813.50|45.47|42.68|-6.1%|48.04|45.12|
|contact|129|0.0|0.001|65.47|85.86|204.21|101.62|126.19|24.2%|104.31|128.63|
|contact|129|0.0|0.0001|122.60|160.84|384.26|122.81|131.52|7.1%|129.60|133.90|
|contact|129|0.5|0.001|843.62|1115.00|2649.99|110.71|160.66|45.1%|112.82|163.03|
|contact|129|0.5|0.0001|3508.21|4630.96|11060.05|170.08|170.08|-0.0%|172.89|171.48|
|large|33|0.0|0.001|14.23|18.70|45.31|19.82|33.14|67.2%|22.21|35.39|
|large|33|0.0|0.0001|27.37|35.79|86.68|25.32|34.94|38.0%|27.56|37.20|
|large|33|0.5|0.001|306.64|405.05|956.16|36.64|60.04|63.8%|39.12|62.39|
|large|33|0.5|0.0001|1364.46|1797.94|4256.85|66.19|70.23|6.1%|69.49|72.59|
|large|129|0.0|0.001|55.37|72.59|176.09|75.58|125.24|65.7%|78.08|127.30|
|large|129|0.0|0.0001|106.90|140.33|346.10|99.46|131.66|32.4%|102.31|133.94|
|large|129|0.5|0.001|1232.91|1623.35|3933.50|142.84|223.03|56.1%|145.43|225.34|
|large|129|0.5|0.0001|6972.20|9199.78|21735.77|294.24|266.86|-9.3%|298.27|268.25|
|mixed|33|0.0|0.001|5.10|6.99|19.09|8.64|11.39|31.8%|12.45|15.16|
|mixed|33|0.0|0.0001|9.13|12.56|33.18|8.99|11.62|29.2%|12.79|15.39|
|mixed|33|0.5|0.001|24.05|32.40|78.94|8.91|16.93|90.0%|12.65|20.74|
|mixed|33|0.5|0.0001|100.21|138.09|332.83|9.63|17.32|79.8%|13.37|21.05|
|mixed|129|0.0|0.001|19.62|27.01|69.87|30.91|40.37|30.6%|36.89|45.92|
|mixed|129|0.0|0.0001|35.64|49.07|125.82|33.66|40.93|21.6%|39.87|46.77|
|mixed|129|0.5|0.001|96.45|132.80|320.11|32.09|59.91|86.7%|37.88|65.89|
|mixed|129|0.5|0.0001|417.76|576.29|1389.19|37.91|60.97|60.9%|44.05|66.81|

## Scope and timing boundaries

One physical lens geometry: lens positions (0,1,-0.4+0.6i), normalized masses (.72,.20,.08). Three tracks, each N=33/129 uniformly spaced epochs. contact: x=.04..16,rho=.075; large: x=-.1..35,rho=.3; mixed: x=-.5..1.1,rho=.03; y=.15 throughout. The VBM pair-COM frame places the first lens at -.2/.92. Both libraries receive identical physical trajectories, LD0/.5, absolute tolerance0, relative tolerance1e-3/1e-4.

CPU0, one thread; Release native build without OpenMP. Seven full API calls per fresh engine/condition process: first cold, second warmup, last five warm median. Engine order fixed, CPU frequency and unrelated load uncontrolled. Default lcbinint runs follow diagnostic runs sequentially, not interleaved with VBM; treat small timing differences cautiously. A separate s=1.0001 geometry-change call is stored; it is a single sample, not a robust isolated construction-time estimate. Constructors are timed separately. API timings include the construction/cache lookup, trajectory transform, route selection, integration, pullbacks and Python result conversion that the respective implementation actually performs.

VBM TripleLightCurve invokes SetLensGeometry and MultiMag2 normally. With Tol=0 the source code corrquad<Tol point gate cannot pass. This is the user-requested relative-only tolerance contract, not VBM default Tol. Both lcbinint algebraic value and gradient modes integrate every positive-radius epoch (method7). In the current triple implementation, algebraic_auto bypasses the normal caustic/point/hex router: LensModel directly calls algebraic_boundary_triple_mag, which unconditionally plans and integrates. The gradient binding also directly plans and integrates. Standard caustic-polyline construction and route selection are therefore absent from these measurements; the user-requested complete routed pipeline is not yet connected. Do not describe this baseline as caustic-inclusive. Generic triple LightCurve without an explicit algebraic backend still selects the standard backend; this test explicitly chooses algebraic_boundary. Cold-versus-warm differences include all API effects; they cannot be called a separately measured caustic construction time.

Detailed diagnostic-API timings, route counts and arrays: REPORT.md/results.json; default-API raw timings and arrays: compact-results.json. summary-default.json contains status counts and all native/SinglePoly differences; accuracy-audit.json retains tight-tolerance followups. No production source was modified during this benchmark. Existing dirty triple optimizations are recorded by source and native hashes.

## Accuracy checks

```json
{
  "full_pipeline_comparison_valid": false,
  "normal_triple_router_connected": false,
  "accuracy_gate_passed": false,
  "conditions": 24,
  "native_nonzero_status": 0,
  "invalid_gradients": 0,
  "above_requested_native_points": 4,
  "tight_audited_disks": 3
}
```

Cross-engine agreement is a diagnostic, not truth. Both engines have nonzero tolerances, so a disagreement above one requested tolerance is investigated at stricter tolerances rather than automatically attributed to one implementation. No derivative finite-difference accuracy certification is made by this lightcurve campaign. Nonconverged/invalid outputs are retained.

## Separate caustic construction component probe

Separate public caustics() component probe, NOT added to or included in the preceding algebraic API timings. Three fresh processes, CPU0 thread CPU milliseconds; constructor separate, seven caustics calls plus changed s=1.0001. Python conversion included. Imports excluded.

Default caustic_bins=1400, 8400 sampled points. Three fresh-process first calls: [10.751069, 10.652624, 10.644564] ms. Warm cache lookup plus Python conversion: [0.021687, 0.020198, 0.020135] ms. Changed geometry calls: [10.732205, 10.496872, 10.58371] ms. These numbers are NOT artificially added to the API table. The real standard-router integration/pullback pipeline must be connected and remeasured before claiming the requested full-path result.

Tight audit {'x': 0.0840625, 'y': 0.15, 'rho': 0.075, 'limb': 0.0}: original values {'value': 10.342059948670414, 'gradient': 10.347258338491795, 'SinglePoly': 10.347264807520936, 'MultiPoly': 10.347264807520943, 'NoPoly': 10.347264807521016, 'compact_value': 10.342059948670414, 'compact_gradient': 10.347258338491795}
```json
[
  {
    "engine": "value",
    "rtol": 0.0001,
    "mu": 10.342059948670418,
    "estimated_error": 0.0009276634809235559,
    "value_converged": true,
    "support": true,
    "method": 7
  },
  {
    "engine": "gradient",
    "rtol": 0.0001,
    "mu": 10.347258338491795,
    "estimated_error": 0.0008497995887642113,
    "value_converged": true,
    "support": true,
    "method": 7
  },
  {
    "engine": "Singlepoly",
    "rtol": 0.0001,
    "mu": 10.347264807520936
  },
  {
    "engine": "Multipoly",
    "rtol": 0.0001,
    "mu": 10.347264807520943
  },
  {
    "engine": "value",
    "rtol": 1e-06,
    "mu": 10.347262308004167,
    "estimated_error": 9.863162363984755e-06,
    "value_converged": true,
    "support": true,
    "method": 7
  },
  {
    "engine": "gradient",
    "rtol": 1e-06,
    "mu": 10.34725834260015,
    "estimated_error": 9.120949254842437e-06,
    "value_converged": true,
    "support": true,
    "method": 7
  },
  {
    "engine": "Singlepoly",
    "rtol": 1e-06,
    "mu": 10.347258424702542
  },
  {
    "engine": "Multipoly",
    "rtol": 1e-06,
    "mu": 10.347258424702606
  },
  {
    "engine": "value",
    "rtol": 1e-07,
    "mu": 10.347258591029737,
    "estimated_error": 9.386243090224182e-07,
    "value_converged": true,
    "support": true,
    "method": 7
  },
  {
    "engine": "gradient",
    "rtol": 1e-07,
    "mu": 10.34725834259947,
    "estimated_error": 3.101649983482494e-07,
    "value_converged": true,
    "support": true,
    "method": 7
  },
  {
    "engine": "Singlepoly",
    "rtol": 1e-07,
    "mu": 10.347258346635238
  },
  {
    "engine": "Multipoly",
    "rtol": 1e-07,
    "mu": 10.347258346635293
  }
]
```

Tight audit {'x': 0.12499999999999997, 'y': 0.15, 'rho': 0.3, 'limb': 0.0}: original values {'value': 5.846142264352645, 'gradient': 5.846745516327097, 'SinglePoly': 5.846105984660822, 'MultiPoly': 5.8461059846607295, 'NoPoly': 5.84610598466074, 'compact_value': 5.846142264352645, 'compact_gradient': 5.846745516327097}
```json
[
  {
    "engine": "value",
    "rtol": 0.0001,
    "mu": 5.846142264352645,
    "estimated_error": 0.0005611026003178076,
    "value_converged": true,
    "support": true,
    "method": 7
  },
  {
    "engine": "gradient",
    "rtol": 0.0001,
    "mu": 5.846745516327097,
    "estimated_error": 0.0004423232725350419,
    "value_converged": true,
    "support": true,
    "method": 7
  },
  {
    "engine": "Singlepoly",
    "rtol": 0.0001,
    "mu": 5.846105984660822
  },
  {
    "engine": "Multipoly",
    "rtol": 0.0001,
    "mu": 5.8461059846607295
  },
  {
    "engine": "value",
    "rtol": 1e-06,
    "mu": 5.846141990531659,
    "estimated_error": 5.7027400638824955e-06,
    "value_converged": true,
    "support": true,
    "method": 7
  },
  {
    "engine": "gradient",
    "rtol": 1e-06,
    "mu": 5.846141409515819,
    "estimated_error": 7.385559822778723e-07,
    "value_converged": true,
    "support": true,
    "method": 7
  },
  {
    "engine": "Singlepoly",
    "rtol": 1e-06,
    "mu": 5.846141160419541
  },
  {
    "engine": "Multipoly",
    "rtol": 1e-06,
    "mu": 5.846141160419435
  },
  {
    "engine": "value",
    "rtol": 1e-07,
    "mu": 5.846141378658871,
    "estimated_error": 5.297810636784239e-07,
    "value_converged": true,
    "support": true,
    "method": 7
  },
  {
    "engine": "gradient",
    "rtol": 1e-07,
    "mu": 5.846141409514748,
    "estimated_error": 3.125010068968965e-07,
    "value_converged": true,
    "support": true,
    "method": 7
  },
  {
    "engine": "Singlepoly",
    "rtol": 1e-07,
    "mu": 5.846141393365811
  },
  {
    "engine": "Multipoly",
    "rtol": 1e-07,
    "mu": 5.84614139336572
  }
]
```

Tight audit {'x': 0.12148437499999998, 'y': 0.15, 'rho': 0.3, 'limb': 0.0}: original values {'value': 5.835730026400082, 'gradient': 5.835065559425848, 'SinglePoly': 5.835693929742279, 'MultiPoly': 5.83569392974228, 'NoPoly': 5.835693929742293, 'compact_value': 5.835730026400082, 'compact_gradient': 5.835065559425848}
```json
[
  {
    "engine": "value",
    "rtol": 0.0001,
    "mu": 5.835730026400082,
    "estimated_error": 0.0005459460647938016,
    "value_converged": true,
    "support": true,
    "method": 7
  },
  {
    "engine": "gradient",
    "rtol": 0.0001,
    "mu": 5.835065559425848,
    "estimated_error": 0.0005514816982186032,
    "value_converged": true,
    "support": true,
    "method": 7
  },
  {
    "engine": "Singlepoly",
    "rtol": 0.0001,
    "mu": 5.835693929742279
  },
  {
    "engine": "Multipoly",
    "rtol": 0.0001,
    "mu": 5.83569392974228
  },
  {
    "engine": "value",
    "rtol": 1e-06,
    "mu": 5.835729957593244,
    "estimated_error": 4.810393870397496e-06,
    "value_converged": true,
    "support": true,
    "method": 7
  },
  {
    "engine": "gradient",
    "rtol": 1e-06,
    "mu": 5.83572972632164,
    "estimated_error": 6.987866761211992e-07,
    "value_converged": true,
    "support": true,
    "method": 7
  },
  {
    "engine": "Singlepoly",
    "rtol": 1e-06,
    "mu": 5.835729510106056
  },
  {
    "engine": "Multipoly",
    "rtol": 1e-06,
    "mu": 5.835729510106081
  },
  {
    "engine": "value",
    "rtol": 1e-07,
    "mu": 5.835729701579436,
    "estimated_error": 5.713936869565219e-07,
    "value_converged": true,
    "support": true,
    "method": 7
  },
  {
    "engine": "gradient",
    "rtol": 1e-07,
    "mu": 5.835729726321617,
    "estimated_error": 2.896217646405901e-07,
    "value_converged": true,
    "support": true,
    "method": 7
  },
  {
    "engine": "Singlepoly",
    "rtol": 1e-07,
    "mu": 5.835729710839479
  },
  {
    "engine": "Multipoly",
    "rtol": 1e-07,
    "mu": 5.835729710839516
  }
]
```
