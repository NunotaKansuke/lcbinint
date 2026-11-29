# Triple direct integration timing

CPU0 thread_time_ns; 4 warmups and 16 rotating/reversed timed calls. Persistent separate state per condition and engine; geometry setup excluded; lcbinint includes support preparation and integral; VBM direct MultiMag/MultiMagDark Tol=0 a2=0. Fresh normal-router screen before timing. No light-curve, hex or source-disc timing. Tight references are saved prior independent VBM runs, diagnostic only.

One lens geometry, 12 source disks, 48 conditions. Linear LD coefficient u=0.5. Each cell below is the median across disks of each disk’s 16-call median; milliseconds. Ratios are computed per disk before aggregation. CPU frequency and unrelated system load are uncontrolled. VBM columns are value only.

| u | rtol | SinglePoly | MultiPoly | NoPoly | lcbinint value | lcbinint value+8 derivatives | median derivative overhead |
|---|---|---|---|---|---|---|---|
|0.0|0.001|0.662|0.852|2.034|0.767|1.127|52.3%|
|0.0|0.0001|1.268|1.631|3.850|0.922|1.365|39.7%|
|0.5|0.001|12.083|15.956|37.491|1.296|2.162|72.0%|
|0.5|0.0001|51.495|68.508|163.900|1.437|2.218|49.9%|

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
|0.07|0.15|0.075|0.0|0.001|0.669|0.850|2.057|1.447|1.615|
|0.07|0.15|0.075|0.0|0.0001|1.340|1.738|4.203|3.221|1.766|
|0.07|0.15|0.075|0.5|0.001|9.473|12.505|29.702|1.801|2.241|
|0.07|0.15|0.075|0.5|0.0001|41.571|54.918|129.214|4.959|2.445|
|0.1|0.15|0.075|0.0|0.001|0.813|1.049|2.519|1.075|1.416|
|0.1|0.15|0.075|0.0|0.0001|1.404|1.859|4.442|1.032|1.368|
|0.1|0.15|0.075|0.5|0.001|11.531|15.183|35.764|1.303|1.921|
|0.1|0.15|0.075|0.5|0.0001|45.197|59.258|141.481|1.361|2.070|
|0.13|0.15|0.075|0.0|0.001|0.843|1.082|2.601|1.129|1.397|
|0.13|0.15|0.075|0.0|0.0001|1.406|1.868|4.466|1.155|1.406|
|0.13|0.15|0.075|0.5|0.001|9.304|12.271|29.361|1.288|1.830|
|0.13|0.15|0.075|0.5|0.0001|38.003|50.284|118.643|1.496|1.938|
|0.1|0.18|0.075|0.0|0.001|0.655|0.854|2.012|0.897|1.080|
|0.1|0.18|0.075|0.0|0.0001|1.205|1.580|3.738|0.992|1.137|
|0.1|0.18|0.075|0.5|0.001|9.058|12.208|27.557|1.086|2.244|
|0.1|0.18|0.075|0.5|0.0001|33.898|45.756|104.260|1.130|2.320|
|0.07|0.15|0.15|0.0|0.001|0.727|0.980|2.194|0.615|0.991|
|0.07|0.15|0.15|0.0|0.0001|1.320|1.746|4.045|0.724|1.053|
|0.07|0.15|0.15|0.5|0.001|10.662|14.017|32.399|0.806|1.593|
|0.07|0.15|0.15|0.5|0.0001|60.783|81.252|187.464|1.377|2.035|
|0.1|0.15|0.15|0.0|0.001|0.615|0.798|1.881|0.596|0.925|
|0.1|0.15|0.15|0.0|0.0001|1.166|1.540|3.529|0.749|1.002|
|0.1|0.15|0.15|0.5|0.001|13.674|17.882|42.362|0.878|1.555|
|0.1|0.15|0.15|0.5|0.0001|56.488|74.423|173.265|1.081|1.697|
|0.13|0.15|0.15|0.0|0.001|0.569|0.751|1.699|0.534|0.798|
|0.13|0.15|0.15|0.0|0.0001|1.123|1.480|3.305|0.600|0.875|
|0.13|0.15|0.15|0.5|0.001|11.304|14.923|34.804|0.730|1.218|
|0.13|0.15|0.15|0.5|0.0001|46.502|62.592|154.536|0.819|1.364|
|0.1|0.18|0.15|0.0|0.001|0.639|0.820|1.958|0.686|1.106|
|0.1|0.18|0.15|0.0|0.0001|1.182|1.526|3.626|0.745|1.187|
|0.1|0.18|0.15|0.5|0.001|12.634|16.728|39.218|0.930|2.084|
|0.1|0.18|0.15|0.5|0.0001|43.670|56.449|133.117|0.981|2.116|
|0.07|0.15|0.3|0.0|0.001|0.573|0.725|1.654|0.796|1.463|
|0.07|0.15|0.3|0.0|0.0001|1.136|1.457|3.356|0.928|1.899|
|0.07|0.15|0.3|0.5|0.001|14.727|19.244|45.672|1.389|3.225|
|0.07|0.15|0.3|0.5|0.0001|71.154|93.282|220.489|2.381|4.488|
|0.1|0.15|0.3|0.0|0.001|0.656|0.825|1.904|0.700|1.091|
|0.1|0.15|0.3|0.0|0.0001|1.235|1.583|3.691|0.916|1.416|
|0.1|0.15|0.3|0.5|0.001|17.179|22.266|53.204|1.364|2.484|
|0.1|0.15|0.3|0.5|0.0001|75.222|99.229|232.857|4.212|3.434|
|0.13|0.15|0.3|0.0|0.001|0.708|0.908|2.132|1.682|1.149|
|0.13|0.15|0.3|0.0|0.0001|1.322|1.690|3.962|2.784|1.419|
|0.13|0.15|0.3|0.5|0.001|17.626|23.107|53.637|4.527|2.279|
|0.13|0.15|0.3|0.5|0.0001|75.609|99.628|231.814|12.267|3.046|
|0.1|0.18|0.3|0.0|0.001|0.749|0.949|2.271|0.739|1.234|
|0.1|0.18|0.3|0.0|0.0001|1.302|1.679|3.963|0.910|1.363|
|0.1|0.18|0.3|0.5|0.001|17.637|23.237|54.252|1.523|2.406|
|0.1|0.18|0.3|0.5|0.0001|74.707|98.307|228.548|2.131|2.748|
