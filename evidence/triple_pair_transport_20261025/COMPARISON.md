# Algebraic work reduction: all three VBM methods

Milliseconds, medians across the same eight distinct source coordinates after geometry warmup; C++ kernel timer, atol=0. Full method settings, actual error checks, failures, paired before/after timings and source provenance are in REPORT.md. Before is the immediately preceding contact proof optimization implementation.

## rtol=0.001, uniform

| Configuration | Before | Algebraic | Singlepoly | Multipoly | Nopoly |
|---|---:|---:|---:|---:|---:|
| regular | 0.130 | 0.121 | 0.146 | 0.171 | 0.278 |
| contact | 1.622 | 1.681 | 0.487 | 0.659 | 1.497 |
| large | 1.959 | 1.773 | 0.436 | 0.638 | 1.632 |
| asymmetric | 1.804 | 1.373 | 0.252 | 0.264 | 0.558 |
| planet | 0.113 | 0.113 | 0.207 | 0.279 | 0.630 |
| far | 0.071 | 0.056 | 0.155 | 0.157 | 0.216 |
| contact_rotated | 1.979 | 1.984 | 0.503 | 0.797 | 1.574 |
| collinear | 1.752 | 2.075 | 0.341 | 0.553 | 1.446 |
| symmetric | 0.295 | 0.384 | 0.142 | 0.366 | 0.300 |

## rtol=0.001, LD u=0.5

| Configuration | Before | Algebraic | Singlepoly | Multipoly | Nopoly |
|---|---:|---:|---:|---:|---:|
| regular | 0.162 | 0.137 | 0.153 | 0.171 | 0.285 |
| contact | 2.396 | 2.418 | 12.126 | 14.895 | 33.060 |
| large | 2.563 | 3.230 | 13.050 | 19.021 | 37.656 |
| asymmetric | 1.678 | 1.870 | 2.397 | 3.189 | 8.026 |
| planet | 0.150 | 0.122 | 0.186 | 0.243 | 0.511 |
| far | 0.073 | 0.060 | 0.125 | 0.198 | 0.226 |
| contact_rotated | 2.184 | 1.858 | 11.264 | 15.928 | 38.394 |
| collinear | 2.024 | 2.202 | 5.020 | 5.843 | 16.710 |
| symmetric | 0.420 | 0.345 | 0.408 | 1.186 | 0.687 |

## rtol=0.0001, uniform

| Configuration | Before | Algebraic | Singlepoly | Multipoly | Nopoly |
|---|---:|---:|---:|---:|---:|
| regular | 0.146 | 0.189 | 0.201 | 0.286 | 0.634 |
| contact | 2.060 | 2.020 | 0.975 | 1.516 | 3.597 |
| large | 2.111 | 2.563 | 0.856 | 1.376 | 3.324 |
| asymmetric | 1.838 | 1.791 | 0.494 | 0.636 | 1.219 |
| planet | 0.166 | 0.164 | 0.303 | 0.502 | 0.905 |
| far | 0.112 | 0.087 | 0.175 | 0.260 | 0.363 |
| contact_rotated | 1.910 | 2.108 | 1.209 | 1.569 | 3.680 |
| collinear | 2.326 | 1.794 | 0.684 | 0.923 | 2.013 |
| symmetric | 0.421 | 0.344 | 0.260 | 0.796 | 0.506 |

## rtol=0.0001, LD u=0.5

| Configuration | Before | Algebraic | Singlepoly | Multipoly | Nopoly |
|---|---:|---:|---:|---:|---:|
| regular | 0.176 | 0.191 | 0.207 | 0.365 | 0.644 |
| contact | 3.055 | 3.005 | 50.279 | 64.381 | 149.472 |
| large | 5.409 | 5.370 | 62.727 | 78.508 | 183.427 |
| asymmetric | 2.126 | 2.189 | 10.506 | 14.401 | 32.929 |
| planet | 0.184 | 0.229 | 0.479 | 0.777 | 1.689 |
| far | 0.089 | 0.084 | 0.201 | 0.330 | 0.481 |
| contact_rotated | 2.915 | 2.373 | 53.034 | 78.083 | 185.280 |
| collinear | 3.170 | 3.077 | 25.784 | 33.536 | 78.173 |
| symmetric | 0.680 | 0.778 | 1.767 | 4.833 | 3.304 |

Nopoly has 16 nonfinite measured calls at the original exactly symmetric LD source, at both tolerances. Nearby fresh-coordinate values in this table are finite and within the requested tolerance. Failures are retained in summary.json.
