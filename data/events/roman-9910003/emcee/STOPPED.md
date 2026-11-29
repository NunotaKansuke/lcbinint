# Stopped exploratory chain

This 8-dimensional chain is retained only as provenance. It was stopped after
232 steps when the error-scale nuisance parameter was removed from the fit.
Do not use it as the final posterior; the replacement run uses a fixed flux
error scale of 1 and writes to `../emcee_fixed_errors/`.

The partial chain's mean acceptance fraction was 0.2714, with per-walker values
from 0.2069 to 0.3405. That is not evidence that proposals were almost never
accepted. Its short length is the limiting factor: after the configured 128
burn-in steps, only 104 steps remain, far below the estimated autocorrelation
times. No posterior summary or figures were produced from this chain.
