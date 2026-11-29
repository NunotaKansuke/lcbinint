# Roman simulated event 9910005

Truth-known Roman F146 injection-recovery input copied from the local GULLS/Hammlet batch100 run.

- Prepared data: `9910005.dat` (`time flux flux_error`, 23,104 rows).
- Raw GULLS product: `9910005.all.lc`; its fourth column is the noiseless truth magnification.
- Truth parameters and generated peak: `truth.json`.
- Source paths, repository checkouts, and SHA-256 hashes: `source.json`.
- Original Hammlet lightcurve: `/rogue1_8/nunota/gulls/runs/examples/roman_static_bound_planet_hammlet_batch100/hammlet_input/lightcurves/9910005.dat`.
- Original GULLS lightcurve: `/rogue1_8/nunota/gulls/runs/examples/roman_static_bound_planet_hammlet_batch100/gulls/raw/roman_static_bound_planet_hammlet_batch100/roman_static_bound_planet_hammlet_batch100_0_0_9910005.all.lc`.

The fit uses only the supplied Roman F146 flux errors (fixed scale 1). As for event 9910003,
the VBM trajectory conversion to lcbinint is `u0_lcbinint=-u0_GULLS` and
`alpha_lcbinint=180 deg-alpha_GULLS`, wrapped to `[-180,180)`.

## Numerical diagnosis and recovery run

The two formerly rejected epochs (indices 5796 and 5802) have closest-caustic
distances `0.808 rho` and `0.841 rho`. The grazing classifier measured the
caustic-to-source distance along polyline segments, but considered only sampled
vertices and vertex-crossing probes when deciding whether the caustic entered
the source disk. It therefore mislabeled a segment-interior crossing as a
tangent and imposed an artificial `0.5% of magnification` error floor. The
classifier now treats a minimum segment distance below `rho` as an entry. The
ordinary adaptive calculation then reports both epochs converged; the full
23,104-point curve has no unconverged rows.

The public `LightCurve.warmup()` calibrated all 23,104 epochs in about 9.8 s:
22,931 point-source, 158 hexadecapole, 10 polar inverse-ray, and 5 Cartesian
inverse-ray rows. Its self-converged reference agrees with the GULLS truth at
RMSE `1.84e-5` and maximum absolute difference `2.87e-4`. The selected per-epoch
plan stays within each warm-up error budget; its maximum difference from the
reference is `1.76e-2`, and its profiled truth chi-square differs from automatic
routing by less than `0.01` in the recorded pilot. Every emcee worker receives
the same serialized warm-up plan. If a proposal leaves the plan's calibrated
geometry neighborhood, that likelihood evaluation falls back to automatic
routing instead of applying stale resolutions.

The earlier fixed-96-bin chain under `emcee_fixed_grid96/` was stopped at step
52 of 512 for this diagnosis. It is an incomplete diagnostic artifact and is
not the recovery result.

Run the truth-centered warm-up injection-recovery test from the repository root:

```sh
python3 -S tests/diagnostics/roman_9910003_emcee.py \
  --event-id 9910005 --steps 512 --burn 128 --walkers 32 --processes 8 \
  --warmup --output-dir data/events/roman-9910005/emcee_warmup
```

Watch the HDF backend's progress with:

```sh
python3 -S tests/diagnostics/watch_roman_9910003_emcee.py \
  --chain-dir data/events/roman-9910005/emcee_warmup --steps 512
```
