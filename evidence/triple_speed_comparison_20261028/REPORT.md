# Triple direct integration timing

CPU0 thread_time_ns; 4 warmups and 16 rotating/reversed timed calls. Persistent separate state per condition and engine; geometry setup excluded; lcbinint includes support preparation and integral; VBM direct MultiMag/MultiMagDark Tol=0 a2=0. Fresh normal-router screen before timing. No light-curve, hex or source-disc timing. Tight references are saved prior independent VBM runs, diagnostic only.

One lens geometry, 12 source disks, 48 conditions. Linear LD coefficient u=0.5. Each cell below is the median across disks of each disk’s 16-call median; milliseconds. Ratios are computed per disk before aggregation. CPU frequency and unrelated system load are uncontrolled. VBM columns are value only.

| u | rtol | SinglePoly | MultiPoly | NoPoly | lcbinint value | lcbinint value+8 derivatives | median derivative overhead |
|---|---|---|---|---|---|---|---|
|0.0|0.001|0.638|0.815|1.894|0.733|1.021|50.2%|
|0.0|0.0001|1.209|1.553|3.652|0.917|1.190|40.3%|
|0.5|0.001|12.317|16.155|38.172|1.233|2.162|81.2%|
|0.5|0.0001|54.215|73.589|172.362|1.402|2.421|56.5%|

## Checks

{
  "conditions": 48,
  "excluded": 0,
  "methods": [
    2
  ],
  "native_nonconverged": [],
  "gradient_invalid": [],
  "above_requested": [],
  "max_relative_difference": 0.0003163367995992844
}

Every condition was freshly screened through the current normal finite-source router (method 2 = image-plane Cartesian integration). No point/hex cases were admitted. Direct integration, not light-curve API, is timed. Repeated-point warm performance includes retained support caches; first calls are retained separately in results.json.

Accuracy comparison uses the saved independent SinglePoly/MultiPoly/NoPoly tight runs at rtol=1e-7 for the identical inputs. These references are diagnostics, not certified truth; the previous reference audit found inter-engine spread up to 9.12e-6. No new derivative finite-difference certification was performed for these 12 disks; gradient_valid indicates usable output, not certified precision. The existing separate gradient regression suite remains the accuracy evidence.

## Per-condition timing

| x | y | rho | u | rtol | SinglePoly | MultiPoly | NoPoly | value | value+derivatives |
|---|---|---|---|---|---|---|---|---|---|
|0.07|0.15|0.075|0.0|0.001|0.680|0.860|2.084|1.440|1.638|
|0.07|0.15|0.075|0.0|0.0001|1.344|1.738|4.219|3.247|1.766|
|0.07|0.15|0.075|0.5|0.001|9.472|12.339|29.612|1.747|2.257|
|0.07|0.15|0.075|0.5|0.0001|42.101|55.238|131.852|5.452|2.528|
|0.1|0.15|0.075|0.0|0.001|0.802|1.032|2.480|1.068|1.378|
|0.1|0.15|0.075|0.0|0.0001|1.552|1.991|4.774|1.117|1.484|
|0.1|0.15|0.075|0.5|0.001|11.653|15.372|36.658|1.254|1.972|
|0.1|0.15|0.075|0.5|0.0001|45.550|60.014|143.419|1.362|2.116|
|0.13|0.15|0.075|0.0|0.001|0.826|1.078|2.555|1.116|1.362|
|0.13|0.15|0.075|0.0|0.0001|1.469|1.935|4.645|1.176|1.436|
|0.13|0.15|0.075|0.5|0.001|9.122|12.107|28.519|1.214|1.787|
|0.13|0.15|0.075|0.5|0.0001|37.708|49.885|118.410|1.442|1.959|
|0.1|0.18|0.075|0.0|0.001|0.591|0.778|1.792|0.810|0.964|
|0.1|0.18|0.075|0.0|0.0001|1.212|1.581|3.740|0.987|1.134|
|0.1|0.18|0.075|0.5|0.001|8.821|11.884|26.864|1.049|2.231|
|0.1|0.18|0.075|0.5|0.0001|33.773|45.418|102.029|1.135|2.372|
|0.07|0.15|0.15|0.0|0.001|0.709|0.924|2.155|0.604|0.976|
|0.07|0.15|0.15|0.0|0.0001|1.313|1.736|4.018|0.719|1.057|
|0.07|0.15|0.15|0.5|0.001|10.629|14.063|32.920|0.894|1.781|
|0.07|0.15|0.15|0.5|0.0001|54.118|75.917|175.871|1.212|1.996|
|0.1|0.15|0.15|0.0|0.001|0.638|0.823|1.929|0.620|0.947|
|0.1|0.15|0.15|0.0|0.0001|1.149|1.517|3.484|0.744|0.996|
|0.1|0.15|0.15|0.5|0.001|13.867|18.324|43.133|0.881|1.636|
|0.1|0.15|0.15|0.5|0.0001|56.970|74.192|174.895|1.156|1.822|
|0.13|0.15|0.15|0.0|0.001|0.566|0.743|1.666|0.535|0.791|
|0.13|0.15|0.15|0.0|0.0001|0.986|1.432|3.053|0.561|0.824|
|0.13|0.15|0.15|0.5|0.001|11.401|15.053|35.464|0.715|1.263|
|0.13|0.15|0.15|0.5|0.0001|54.313|72.987|169.828|0.868|1.528|
|0.1|0.18|0.15|0.0|0.001|0.563|0.704|1.709|0.585|0.986|
|0.1|0.18|0.15|0.0|0.0001|1.261|1.625|3.858|0.788|1.247|
|0.1|0.18|0.15|0.5|0.001|12.981|16.939|39.686|0.965|2.219|
|0.1|0.18|0.15|0.5|0.0001|42.533|65.011|153.311|1.078|2.471|
|0.07|0.15|0.3|0.0|0.001|0.569|0.722|1.654|0.797|1.454|
|0.07|0.15|0.3|0.0|0.0001|1.175|1.511|3.481|0.960|1.966|
|0.07|0.15|0.3|0.5|0.001|14.236|18.636|44.229|1.309|3.232|
|0.07|0.15|0.3|0.5|0.0001|66.507|86.363|207.225|2.163|4.202|
|0.1|0.15|0.3|0.0|0.001|0.638|0.808|1.860|0.669|1.048|
|0.1|0.15|0.3|0.0|0.0001|1.205|1.525|3.565|0.873|1.325|
|0.1|0.15|0.3|0.5|0.001|16.214|21.484|51.037|1.253|2.432|
|0.1|0.15|0.3|0.5|0.0001|70.490|93.345|211.667|4.796|3.185|
|0.13|0.15|0.3|0.0|0.001|0.655|0.844|1.975|1.565|1.059|
|0.13|0.15|0.3|0.0|0.0001|1.036|1.320|3.104|2.192|1.093|
|0.13|0.15|0.3|0.5|0.001|16.388|20.801|48.520|4.276|2.173|
|0.13|0.15|0.3|0.5|0.0001|70.272|90.937|209.400|11.424|2.804|
|0.1|0.18|0.3|0.0|0.001|0.599|0.758|1.831|0.594|0.994|
|0.1|0.18|0.3|0.0|0.0001|1.009|1.301|3.086|0.720|1.071|
|0.1|0.18|0.3|0.5|0.001|16.436|21.427|49.695|1.305|2.152|
|0.1|0.18|0.3|0.5|0.0001|67.931|90.579|189.818|1.932|2.641|

## Separate work-counter check

counts.json records an untimed repeated-state work check. Seven conditions have faster gradient timing than scalar timing. The derivative-owned route makes different chart and refinement choices. Example: rho=.075, center (.07,.15), U, rtol1e-4 uses 41 scalar refinements versus 14 in the derivative route; continued radii are 880 versus 19, while the gradient route actually evaluates derivatives 394 times. For rho=.3, center (.13,.15), LD, rtol1e-4, angular value evaluations are 64528 versus 13084. Counters do not measure identical units across every route (notably scalar U value_evaluations is uninstrumented and zero); do not compare those zeros as absence of work. These derivative results are usable, but this timing campaign does not add an independent gradient accuracy check for every disk.
