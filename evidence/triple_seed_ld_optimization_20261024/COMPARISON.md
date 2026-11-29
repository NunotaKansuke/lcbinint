# Algebraic work reduction: all three VBM methods

Milliseconds, medians across the same eight distinct source coordinates after geometry warmup; C++ kernel timer, atol=0. Full method settings, actual error checks, failures, paired before/after timings and source provenance are in REPORT.md. Before is the previous work-reduction implementation.

## rtol=0.001, uniform

| Configuration | Before | Algebraic | Singlepoly | Multipoly | Nopoly |
|---|---:|---:|---:|---:|---:|
| regular | 0.253 | 0.227 | 0.101 | 0.164 | 0.250 |
| contact | 1.869 | 1.863 | 0.437 | 0.584 | 1.322 |
| large | 2.280 | 2.078 | 0.400 | 0.717 | 1.443 |
| asymmetric | 1.665 | 1.889 | 0.173 | 0.240 | 0.573 |
| planet | 0.152 | 0.110 | 0.144 | 0.212 | 0.434 |
| far | 0.076 | 0.054 | 0.105 | 0.140 | 0.199 |
| contact_rotated | 1.917 | 1.854 | 0.434 | 0.618 | 1.657 |
| collinear | 2.035 | 2.253 | 0.370 | 0.404 | 1.168 |
| symmetric | 0.305 | 0.278 | 0.138 | 0.343 | 0.213 |

## rtol=0.001, LD u=0.5

| Configuration | Before | Algebraic | Singlepoly | Multipoly | Nopoly |
|---|---:|---:|---:|---:|---:|
| regular | 0.283 | 0.118 | 0.157 | 0.152 | 0.259 |
| contact | 2.184 | 2.928 | 8.951 | 12.902 | 28.904 |
| large | 2.795 | 2.734 | 11.590 | 13.836 | 33.001 |
| asymmetric | 1.765 | 1.742 | 2.115 | 2.723 | 6.222 |
| planet | 0.201 | 0.105 | 0.146 | 0.213 | 0.453 |
| far | 0.067 | 0.061 | 0.109 | 0.174 | 0.205 |
| contact_rotated | 2.686 | 2.883 | 10.560 | 13.551 | 33.216 |
| collinear | 2.634 | 3.127 | 4.065 | 5.943 | 12.930 |
| symmetric | 0.418 | 0.301 | 0.402 | 0.912 | 0.649 |

## rtol=0.0001, uniform

| Configuration | Before | Algebraic | Singlepoly | Multipoly | Nopoly |
|---|---:|---:|---:|---:|---:|
| regular | 0.282 | 0.236 | 0.182 | 0.262 | 0.448 |
| contact | 1.949 | 1.983 | 0.866 | 1.243 | 2.939 |
| large | 2.323 | 2.280 | 0.804 | 1.012 | 2.569 |
| asymmetric | 1.874 | 1.743 | 0.340 | 0.468 | 1.353 |
| planet | 0.210 | 0.216 | 0.375 | 0.407 | 0.813 |
| far | 0.101 | 0.078 | 0.176 | 0.229 | 0.323 |
| contact_rotated | 2.618 | 2.234 | 1.063 | 1.130 | 2.703 |
| collinear | 2.969 | 2.920 | 0.854 | 0.808 | 2.177 |
| symmetric | 0.348 | 0.457 | 0.266 | 0.565 | 0.407 |

## rtol=0.0001, LD u=0.5

| Configuration | Before | Algebraic | Singlepoly | Multipoly | Nopoly |
|---|---:|---:|---:|---:|---:|
| regular | 0.469 | 0.136 | 0.185 | 0.266 | 0.447 |
| contact | 2.684 | 2.619 | 44.368 | 58.494 | 133.972 |
| large | 4.957 | 4.461 | 51.466 | 69.119 | 162.668 |
| asymmetric | 2.082 | 2.040 | 9.037 | 12.768 | 29.345 |
| planet | 0.322 | 0.159 | 0.429 | 0.537 | 1.201 |
| far | 0.091 | 0.081 | 0.181 | 0.276 | 0.334 |
| contact_rotated | 2.795 | 2.712 | 46.803 | 63.267 | 144.752 |
| collinear | 3.068 | 2.722 | 20.646 | 27.913 | 64.808 |
| symmetric | 0.631 | 0.634 | 1.545 | 4.171 | 3.205 |

Nopoly has 16 nonfinite measured calls at the original exactly symmetric LD source, at both tolerances. Nearby fresh-coordinate values in this table are finite and within the requested tolerance. Failures are retained in summary.json.
