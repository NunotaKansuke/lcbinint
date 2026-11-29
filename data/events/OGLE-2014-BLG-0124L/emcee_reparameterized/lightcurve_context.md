# OGLE-2014-BLG-0124 light-curve plot

The figure shows all 8369 OGLE-IV I-band observations and the model generated
from the highest-log-probability retained sample of the emcee pilot chain. The
model uses the saved linear source and baseline flux fit. The lower panel is a
±15-day zoom around the maximum of the plotted sample model.

The sample has χ²/ν = 2.5521, but the chain is not converged. The
displayed `f_err = 1.5804` comes from that best retained sample; zoom-panel
error bars are the reported magnitude uncertainties multiplied by this value.
Do not interpret the curve or error scaling as a final posterior fit.

The angle passed to `lcbinint` is `alpha_lcbinint = -alpha_Udalski`. The native
extension was loaded from `/rogue1_8/nunota/lcbinint/build/lcbinint/_lcbinint.cpython-310-x86_64-linux-gnu.so`. Input data SHA-256:
`cc8cc930862ebbba10b6dab5c2b85a5a88a72b601e893d25102b304bc66694d3`.

Reproduce with:

```bash
python3 -S tests/diagnostics/plot_ogle2014_blg0124_emcee_lightcurve.py
```
