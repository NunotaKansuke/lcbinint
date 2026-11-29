# Triple lightcurve routing overhead

The adopted change retains critical-root proposals and phase partitions across nearby lens updates, revalidates all geometry-dependent certificates, tries the full contraction proof before Newton polishing, and avoids rebuilding only ancestors whose covers had failed. See IMPLEMENTATION.md for fallbacks and rejected trials. Value tolerances, shortcut eligibility distances and integral/tangent algorithms are unchanged. Both scalar and tangent paths use the change.

## Caustic-clearance component only

Six rotated serial before/after process pairs on CPU0; C++ steady-clock elapsed milliseconds for 129 caustic-clearance queries, 40 curves each, first two discarded. Changed curves alternate separation 1/1.0001; no flux, support-plan construction or Python included. Wall-time results remain sensitive to external load.

| Query workload | Before ms | After ms | Reduction |
|---|---:|---:|---:|
|warm|1.592|1.604|-0.7%|
|changed|6.870|5.174|24.7%|

This component excludes centre-image solving, hex stencils, image support planning, integration and Python. Its speedup is not a whole-API speedup. Cold construction is unchanged.

## Caustic-focused x=-0.5..1.1

129 epochs, y=0.15, rho=0.03; lenses (0,1,-0.4+0.6i), masses (0.72,0.20,0.08). Ordinary default static triple LightCurve API, values or values plus ten analytic parameter tangents. All times milliseconds.

Seven independent persistent subprocesses, all CPU0, serial rotated/reversed round-robin requests. No backend flag in ordinary lcbinint magnification(). VBM TripleLightCurve SinglePoly/MultiPoly/NoPoly. Each constructor and first API call are cold. Two warmups and eight timed calls per engine; cold and changed-geometry times separate. Thread CPU milliseconds inside each worker exclude IPC/imports/serialization. Calls include actual lazy caustic-tree construction, routing, value/tangent and API conversion. No builds or validation concurrently. CPU frequency and external load uncontrolled. VBM Tol=0/RelTol=request, so its current corrquad<Tol point gate cannot pass; this is the requested relative-only contract, not VBM default Tol. Additional changed samples alternate s=1.0001/1.0002 eight times; changed medians are reported. The before native package is frozen in before-package, with hashes in provenance.json.

| LD | reltol | SinglePoly | MultiPoly | NoPoly | Old value | New value | Old tangent | New tangent |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|0.0|0.001|28.808|39.714|102.648|49.767|49.732|61.811|61.851|
|0.0|0.0001|52.626|72.116|185.209|53.756|53.970|63.052|63.249|
|0.5|0.001|141.670|194.964|469.407|51.690|51.825|81.671|81.896|
|0.5|0.0001|604.919|835.574|2013.198|60.056|60.329|83.395|83.593|

**Lens geometry changes each call** (same relative-only tolerance contract; VBM columns remain values only):

| LD | reltol | SinglePoly | MultiPoly | NoPoly | Old value | New value | Old tangent | New tangent |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|0.0|0.001|28.902|39.790|101.383|59.465|57.199|71.793|68.914|
|0.0|0.0001|52.664|72.162|183.441|63.367|61.150|72.955|70.574|
|0.5|0.001|141.768|193.699|464.372|61.374|59.156|91.800|89.088|
|0.5|0.0001|613.764|843.986|2032.113|71.037|69.120|93.761|91.246|

**Constructor plus first call**, retained separately; one cold sample per engine, so avoid interpreting small differences as gains:

| LD | reltol | SinglePoly | MultiPoly | NoPoly | Old value | New value | Old tangent | New tangent |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|0.0|0.001|28.878|39.713|102.660|61.195|60.955|73.108|73.113|
|0.0|0.0001|52.642|72.457|185.040|65.297|65.395|74.111|75.021|
|0.5|0.001|142.151|195.530|470.195|63.128|63.233|93.409|93.510|
|0.5|0.0001|613.946|827.580|2022.711|71.083|71.254|90.513|94.031|

## Wider x=-2..2

129 epochs, y=0.15, rho=0.03; lenses (0,1,-0.4+0.6i), masses (0.72,0.20,0.08). Ordinary default static triple LightCurve API, values or values plus ten analytic parameter tangents. All times milliseconds.

Seven independent persistent subprocesses, all CPU0, serial rotated/reversed round-robin requests. No backend flag in ordinary lcbinint magnification(). VBM TripleLightCurve SinglePoly/MultiPoly/NoPoly. Each constructor and first API call are cold. Two warmups and eight timed calls per engine; cold and changed-geometry times separate. Thread CPU milliseconds inside each worker exclude IPC/imports/serialization. Calls include actual lazy caustic-tree construction, routing, value/tangent and API conversion. No builds or validation concurrently. CPU frequency and external load uncontrolled. VBM Tol=0/RelTol=request, so its current corrquad<Tol point gate cannot pass; this is the requested relative-only contract, not VBM default Tol. Additional changed samples alternate s=1.0001/1.0002 eight times; changed medians are reported. The before native package is frozen in before-package, with hashes in provenance.json.

| LD | reltol | SinglePoly | MultiPoly | NoPoly | Old value | New value | Old tangent | New tangent |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|0.0|0.001|24.082|31.837|65.689|22.660|22.774|27.212|27.278|
|0.0|0.0001|42.210|55.887|115.784|31.951|32.282|34.133|34.268|
|0.5|0.001|70.966|96.403|218.482|23.837|24.036|36.064|36.239|
|0.5|0.0001|274.269|376.579|886.516|36.729|36.499|42.959|43.191|

**Lens geometry changes each call** (same relative-only tolerance contract; VBM columns remain values only):

| LD | reltol | SinglePoly | MultiPoly | NoPoly | Old value | New value | Old tangent | New tangent |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|0.0|0.001|24.114|31.905|65.843|29.567|28.166|34.409|32.813|
|0.0|0.0001|42.319|56.083|116.291|38.067|37.489|41.171|39.759|
|0.5|0.001|70.919|96.463|218.533|30.483|29.205|42.965|41.365|
|0.5|0.0001|275.014|377.228|889.364|42.840|41.664|49.505|48.256|

**Constructor plus first call**, retained separately; one cold sample per engine, so avoid interpreting small differences as gains:

| LD | reltol | SinglePoly | MultiPoly | NoPoly | Old value | New value | Old tangent | New tangent |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|0.0|0.001|24.115|31.788|65.682|31.014|30.999|35.412|35.545|
|0.0|0.0001|42.205|55.865|116.134|40.139|40.348|42.046|42.186|
|0.5|0.001|70.971|96.298|218.367|31.941|32.298|44.481|44.582|
|0.5|0.0001|274.267|376.592|885.988|44.432|44.489|50.699|50.918|

## Validation

27 Python regressions and 30 CTest tests pass. Seven physical lens configurations, two radii, uniform/linear LD, relative1e-3/1e-4, both native modes: 1008 epoch results, zero nonconvergence, invalid tangents or scalar errors above the request relative to tighter VBM SinglePoly/MultiPoly values (relative1e-7, absolute0). Existing API regressions test parameter tangents using finite differences. Fresh/refreshed tree tests compare topology counts to independently solved physical images, including large geometry jumps.

Maximum relative scalar change from the frozen before package across timed ordinary-API warm diagnostics and geometry-change samples: 0. All compared warm route sequences identical: True. Raw values, flags, routes and reference differences are retained. Finite tests are not a universal accuracy certificate.

All timing processes run serially on CPU0 with one thread. Thread CPU times exclude IPC/imports/serialization but include public API overhead, routing/proofs and integration. Before/after workers and the three VBM methods have independent persistent process state. CPU frequency and external load remain uncontrolled. No builds or validation ran concurrently with these final measurements.
