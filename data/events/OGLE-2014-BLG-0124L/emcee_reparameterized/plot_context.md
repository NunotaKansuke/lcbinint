# OGLE-2014-BLG-0124 emcee pilot plots

These plots are diagnostic views of `chain.npz`. They use all 24 walkers
after discarding the first 64 of 512 steps (10,752 stored walker states).
The walkers are correlated, so that count is not an independent sample count.

The run is **not converged**: the retained length is 448 steps per walker, while the estimated maximum integrated autocorrelation time is 68.8 steps. In addition, `log10(rho)` reaches the lower prior boundary at -5. These figures must not be read as final posterior constraints.

The corner contours are smoothed empirical highest-density contours at 68% and
95% of the plotted pilot-chain points. The orange dotted line marks the lower
`log10(rho)` prior edge. The trace figure shows all steps and shades the discarded
burn-in.

Input photometry: 8369 OGLE-IV I-band points, SHA-256
`cc8cc930862ebbba10b6dab5c2b85a5a88a72b601e893d25102b304bc66694d3`. Sampling and model details are in
[`summary.json`](summary.json).

Reproduce with:

```bash
python3 tests/diagnostics/plot_ogle2014_blg0124_emcee.py
```
