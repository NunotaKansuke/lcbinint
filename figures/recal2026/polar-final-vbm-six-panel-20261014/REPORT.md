# final adaptive polar kernel (radial discovery bins=4, angular ratio=256, analytic fold-residual correction) vs saved VBM: six-panel comparison

The four six-panel figures compare final adaptive polar kernel (radial discovery bins=4, angular ratio=256, analytic fold-residual correction) at relative targets 1e-3 and 1e-4 against the saved direct VBM kernel timings and independent RelTol=1e-6 values. Each panel uses the same 7,216 geometries at two tolerances (14,432 native results); the measured candidate rows remain in the paired campaign directory.

Each timed evaluation uses one relative-tolerance request. The explicit polar route starts from four radial discovery bins and angular ratio 256 (maximum angular depth 18). Adaptive angular/radial quadrature, stationary-root continuation, checked limb-root brackets, and analytic single-fold residual correction are inside the native timer. Center image roots are outside timing; caustic setup and one warm request are untimed. The final candidate timings are the median of three calls from the paired final campaign. Saved direct-VBM times are historical and were not retimed in that campaign.

The lower panels show actual relative difference from the saved VBM RelTol=1e-6 magnification, summarized as cell p95. They are not a mathematical error certificate. Rejected, inaccurate, and exceptional rows remain in joined.tsv and summary counts.

| profile | target | finite / rows | estimated accepted | actual pass | false accepts | median VBM / current | p95 relative error | median current ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|uniform|0.001|3608/3608|3608|3608|0|0.09808|1.956e-05|0.7344|
|uniform|0.0001|3608/3608|3608|3607|1|0.1407|1.264e-06|0.8885|
|linear|0.001|3608/3608|3608|3608|0|0.4455|2.094e-05|0.8259|
|linear|0.0001|3608/3608|3608|3606|2|1.477|7.809e-06|0.9907|

The input cohort is a q-rho coverage corpus rather than an iid speed sample. The error estimator remains an empirical estimate, not a general mathematical guarantee.


## Timing and reference scope

All four lower-row error maps now use the same color boundaries (1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3), so their colors can be compared directly across tolerance targets.

The panels compare final polar timings with the saved direct BinaryMag/BinaryMagDark timings and compare magnifications with the saved VBM RelTol=1e-6 values. The final polar timings come from the source-identified paired campaign in `tests/diagnostics/results/recal2026/polar-speed-20261014/fold-footprint-final-full/`; the VBM timings and reference magnifications were retained from the six-panel input corpus. The lower panels show reference disagreement, not a certified error bound.

Relative to the selected radial-hybrid predecessor, the final candidate adds zero saved-reference disagreements. Three older disagreements against the VBM reference remain visible below.

Three historical saved-reference disagreements remain visible at 1e-4 (uniform geometry 1361; linear limb-darkening geometries 1366 and 3486). An independent high-precision Green-boundary calculation supports the polar result for uniform geometry 1361. The two linear limb-darkening cases remain unresolved against an independent reference.

The speed ratios against the previously selected radial-hybrid implementation are separate from the VBM comparison in the panels:

| profile | target | median previous/current | current median ms |
|---|---:|---:|---:|
|uniform|0.001|1.291x|0.7344|
|uniform|0.0001|1.424x|0.8885|
|linear|0.001|1.244x|0.8259|
|linear|0.0001|1.379x|0.9907|

Against the saved direct VBM timings shown in the upper panels, the polar median is slower for both uniform targets and linear limb darkening at 1e-3. It is faster for linear limb darkening at 1e-4 (median VBM/polar time 1.477). The VBM timings were not retimed alongside the final polar campaign.


Render this figure from the saved final campaign with `python tests/diagnostics/recal2026/render_polar_final_six_panel_20261014.py`. The plotting script checks that every saved benchmark input and current numerical source hash matches the final campaign before it renders.
