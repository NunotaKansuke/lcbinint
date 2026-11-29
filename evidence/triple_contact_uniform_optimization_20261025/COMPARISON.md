# Algebraic work reduction: all three VBM methods

Milliseconds, medians across the same eight distinct source coordinates after geometry warmup; C++ kernel timer, atol=0. Full method settings, actual error checks, failures, paired before/after timings and source provenance are in REPORT.md. Before is the previous seed/LD optimization implementation.

## rtol=0.001, uniform

| Configuration | Before | Algebraic | Singlepoly | Multipoly | Nopoly |
|---|---:|---:|---:|---:|---:|
| regular | 0.310 | 0.121 | 0.101 | 0.187 | 0.250 |
| contact | 1.886 | 1.923 | 0.433 | 0.575 | 1.899 |
| large | 2.198 | 1.955 | 0.397 | 0.546 | 1.502 |
| asymmetric | 1.628 | 1.420 | 0.183 | 0.239 | 0.636 |
| planet | 0.106 | 0.105 | 0.152 | 0.249 | 0.436 |
| far | 0.054 | 0.059 | 0.117 | 0.139 | 0.216 |
| contact_rotated | 2.202 | 1.556 | 0.529 | 0.562 | 1.402 |
| collinear | 2.368 | 1.847 | 0.319 | 0.470 | 0.990 |
| symmetric | 0.297 | 0.272 | 0.120 | 0.383 | 0.218 |

## rtol=0.001, LD u=0.5

| Configuration | Before | Algebraic | Singlepoly | Multipoly | Nopoly |
|---|---:|---:|---:|---:|---:|
| regular | 0.113 | 0.116 | 0.105 | 0.153 | 0.353 |
| contact | 2.154 | 2.053 | 9.679 | 12.325 | 30.055 |
| large | 3.191 | 2.754 | 11.397 | 13.952 | 34.085 |
| asymmetric | 2.235 | 1.529 | 2.912 | 2.910 | 7.266 |
| planet | 0.106 | 0.110 | 0.146 | 0.198 | 0.448 |
| far | 0.053 | 0.062 | 0.110 | 0.143 | 0.251 |
| contact_rotated | 2.440 | 2.031 | 10.358 | 13.691 | 32.602 |
| collinear | 2.771 | 2.247 | 4.202 | 5.266 | 12.677 |
| symmetric | 0.393 | 0.307 | 0.525 | 1.004 | 0.613 |

## rtol=0.0001, uniform

| Configuration | Before | Algebraic | Singlepoly | Multipoly | Nopoly |
|---|---:|---:|---:|---:|---:|
| regular | 0.267 | 0.131 | 0.219 | 0.259 | 0.438 |
| contact | 2.025 | 1.626 | 0.851 | 1.218 | 2.781 |
| large | 2.853 | 1.943 | 0.775 | 1.004 | 2.409 |
| asymmetric | 1.938 | 1.627 | 0.336 | 0.521 | 1.098 |
| planet | 0.218 | 0.166 | 0.269 | 0.360 | 0.820 |
| far | 0.088 | 0.081 | 0.175 | 0.229 | 0.321 |
| contact_rotated | 2.276 | 1.642 | 0.835 | 1.178 | 3.130 |
| collinear | 2.325 | 1.809 | 0.595 | 0.781 | 1.819 |
| symmetric | 0.422 | 0.317 | 0.226 | 0.732 | 0.446 |

## rtol=0.0001, LD u=0.5

| Configuration | Before | Algebraic | Singlepoly | Multipoly | Nopoly |
|---|---:|---:|---:|---:|---:|
| regular | 0.135 | 0.143 | 0.183 | 0.266 | 0.447 |
| contact | 2.650 | 2.642 | 42.114 | 57.764 | 136.177 |
| large | 4.826 | 4.128 | 51.507 | 68.887 | 165.585 |
| asymmetric | 2.214 | 1.947 | 10.114 | 12.159 | 29.270 |
| planet | 0.163 | 0.170 | 0.494 | 0.538 | 1.330 |
| far | 0.078 | 0.084 | 0.208 | 0.234 | 0.332 |
| contact_rotated | 2.625 | 2.371 | 48.791 | 62.516 | 158.056 |
| collinear | 2.967 | 2.852 | 20.123 | 26.334 | 64.776 |
| symmetric | 0.589 | 0.663 | 1.739 | 4.287 | 2.674 |

Nopoly has 16 nonfinite measured calls at the original exactly symmetric LD source, at both tolerances. Nearby fresh-coordinate values in this table are finite and within the requested tolerance. Failures are retained in summary.json.
