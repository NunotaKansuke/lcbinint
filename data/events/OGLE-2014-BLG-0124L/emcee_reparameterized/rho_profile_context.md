# Conditional rho profile

At each plotted `rho`, all other nonlinear parameters are fixed at the best
retained sample (`rho = 0.001420901` before the scan). Source and baseline
fluxes are refit linearly, and the same log-flat `f_err` likelihood is
analytically marginalized. The prior lower edge `rho = 1e-05` is
-25.89 log-likelihood units below the best point on this conditional
slice.

This is **not** the marginal posterior for `rho`: other parameters are not
re-optimized or integrated out, and the emcee chain is not converged. It shows
that the best light-curve fit itself does not prefer the lower-bound radius
when the remaining parameters are held fixed; the corner-plot lower-bound
samples are consistent with the chain's unresolved joint exploration; they do
not establish posterior support for the prior boundary.

Reproduce with:

```bash
python3 -S tests/diagnostics/profile_ogle2014_blg0124_rho.py
```
