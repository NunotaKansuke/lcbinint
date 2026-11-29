# Roman 9910005 corner + light curve

`corner_lightcurve.png` overlays the final 30,000-step lcbinint and VBM
posteriors with the injected truth. The upper-right empty region contains a
golden-ratio-like view of the event around `t0`: observed Roman F146 magnitudes
are gray points and the best lcbinint model is the single red curve. Labels and
data markers are enlarged for paper-scale reading. Directly below it, a compact
lens-plane panel shows the same best-fit caustic in gray and source trajectory
in blue.
Both inserted panels omit horizontal grid lines; their major ticks are longer
and heavier, with enlarged labels and a top-left geometry legend.

The model line is evaluated on a dedicated uniform midpoint grid of 2,400
points spanning `t0 ± 1 day` (`0.0008333 day` spacing). The observed epochs
are used for the data markers and for profiling the linear `Fs`/`Fbase` terms,
but never as the model plotting grid. Magnitudes use the GULLS F146 source
magnitude (`27.469`) and `m = m_source - 2.5 log10(F/Fs)`. The vertical limits
use the model range and the central 98% of the data points so isolated noise
excursions do not flatten the peak.

The geometry panel uses `coordinates="vbm"` for both `caustics()` and
`source_trajectory()`; no additional axis rotation or sign flip is applied.

Reproduce it from the repository root with:

```sh
PYTHONPATH=/home/nunota/.miniconda3/envs/myenv/lib/python3.10/site-packages \
python3 -S tests/diagnostics/plot_roman_9910005_corner_lightcurve.py \
  --burn 128 --max-corner-samples 20000 --lightcurve-half-width 1 \
  --model-points 2400
```

The PNG is rendered at 240 dpi.
