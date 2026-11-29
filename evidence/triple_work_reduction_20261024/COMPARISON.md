# Algebraic work reduction: all three VBM methods

Milliseconds, medians across the same eight distinct source coordinates after geometry warmup; C++ kernel timer, atol=0. Full method settings, actual error checks, failures, paired before/after timings and source provenance are in REPORT.md. Before is the previous comparison-audit implementation.

## rtol=0.001, uniform

| Configuration | Before | Algebraic | Singlepoly | Multipoly | Nopoly |
|---|---:|---:|---:|---:|---:|
| regular | 0.308 | 0.331 | 0.143 | 0.147 | 0.276 |
| contact | 3.383 | 2.096 | 0.535 | 0.775 | 1.733 |
| large | 3.163 | 3.001 | 0.459 | 0.585 | 1.348 |
| asymmetric | 2.697 | 1.834 | 0.200 | 0.269 | 0.745 |
| planet | 0.175 | 0.166 | 0.157 | 0.212 | 0.493 |
| far | 0.066 | 0.066 | 0.117 | 0.158 | 0.258 |
| contact_rotated | 3.415 | 2.369 | 0.433 | 0.620 | 1.425 |
| collinear | 3.431 | 2.387 | 0.343 | 0.444 | 1.104 |
| symmetric | 0.369 | 0.302 | 0.139 | 0.329 | 0.293 |

## rtol=0.001, LD u=0.5

| Configuration | Before | Algebraic | Singlepoly | Multipoly | Nopoly |
|---|---:|---:|---:|---:|---:|
| regular | 0.380 | 0.346 | 0.105 | 0.169 | 0.298 |
| contact | 2.931 | 2.578 | 10.302 | 13.718 | 33.038 |
| large | 4.369 | 3.468 | 11.605 | 16.175 | 35.411 |
| asymmetric | 2.489 | 1.944 | 1.963 | 2.922 | 6.672 |
| planet | 0.193 | 0.174 | 0.148 | 0.221 | 0.497 |
| far | 0.072 | 0.071 | 0.121 | 0.159 | 0.204 |
| contact_rotated | 3.125 | 2.868 | 10.712 | 14.492 | 38.201 |
| collinear | 3.856 | 2.516 | 4.518 | 6.277 | 14.097 |
| symmetric | 0.535 | 0.343 | 0.377 | 0.913 | 0.698 |

## rtol=0.0001, uniform

| Configuration | Before | Algebraic | Singlepoly | Multipoly | Nopoly |
|---|---:|---:|---:|---:|---:|
| regular | 0.286 | 0.293 | 0.203 | 0.293 | 0.463 |
| contact | 3.288 | 2.052 | 0.944 | 1.218 | 2.754 |
| large | 3.909 | 2.587 | 0.768 | 1.109 | 2.873 |
| asymmetric | 2.364 | 1.813 | 0.373 | 0.597 | 1.622 |
| planet | 0.246 | 0.207 | 0.301 | 0.376 | 1.085 |
| far | 0.128 | 0.126 | 0.195 | 0.228 | 0.363 |
| contact_rotated | 2.852 | 2.101 | 0.840 | 1.268 | 2.996 |
| collinear | 2.910 | 2.674 | 0.660 | 0.770 | 1.826 |
| symmetric | 0.386 | 0.415 | 0.266 | 0.629 | 0.473 |

## rtol=0.0001, LD u=0.5

| Configuration | Before | Algebraic | Singlepoly | Multipoly | Nopoly |
|---|---:|---:|---:|---:|---:|
| regular | 0.790 | 0.515 | 0.203 | 0.288 | 0.547 |
| contact | 4.902 | 3.146 | 53.048 | 60.352 | 143.599 |
| large | 7.213 | 6.025 | 53.239 | 72.234 | 179.359 |
| asymmetric | 2.933 | 2.376 | 9.824 | 12.227 | 32.127 |
| planet | 0.255 | 0.245 | 0.489 | 0.637 | 1.338 |
| far | 0.127 | 0.126 | 0.199 | 0.326 | 0.364 |
| contact_rotated | 4.038 | 3.546 | 53.889 | 64.137 | 163.081 |
| collinear | 4.323 | 3.448 | 23.181 | 27.527 | 69.389 |
| symmetric | 0.811 | 0.738 | 1.730 | 4.406 | 2.971 |

Nopoly has 16 nonfinite measured calls at the original exactly symmetric LD source, at both tolerances. Nearby fresh-coordinate values in this table are finite and within the requested tolerance. Failures are retained in summary.json.
