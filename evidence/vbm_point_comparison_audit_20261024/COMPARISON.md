# Three VBM methods versus algebraic

All times below are medians in milliseconds across eight distinct source coordinates, after geometry warmup. CPU 0, direct C++ numerical kernels, atol=0. See REPORT.md for accuracy, repeat-point timings, source inputs, and limitations. Every listed fresh-source value meets the requested tolerance against the strict reference. Nopoly has a separate nonfinite failure at the original exactly symmetric LD source; it is retained in summary.json and must not be inferred absent from the nearby-coordinate table.

## rtol=0.001, uniform

| Configuration | Algebraic | Singlepoly | Multipoly | Nopoly |
|---|---:|---:|---:|---:|
| regular | 0.275 | 0.144 | 0.147 | 0.251 |
| contact | 2.527 | 0.503 | 0.647 | 1.470 |
| large | 2.731 | 0.401 | 0.518 | 1.487 |
| asymmetric | 2.088 | 0.171 | 0.263 | 0.726 |
| planet | 0.159 | 0.143 | 0.194 | 0.460 |
| far | 0.066 | 0.107 | 0.209 | 0.196 |
| contact_rotated | 2.434 | 0.448 | 0.561 | 1.513 |
| collinear | 2.744 | 0.311 | 0.471 | 0.958 |
| symmetric | 0.361 | 0.119 | 0.352 | 0.295 |

## rtol=0.001, LD u=0.5

| Configuration | Algebraic | Singlepoly | Multipoly | Nopoly |
|---|---:|---:|---:|---:|
| regular | 0.352 | 0.104 | 0.153 | 0.259 |
| contact | 3.631 | 9.361 | 12.302 | 28.182 |
| large | 4.543 | 10.852 | 14.358 | 34.419 |
| asymmetric | 2.613 | 1.966 | 2.734 | 6.400 |
| planet | 0.187 | 0.155 | 0.213 | 0.449 |
| far | 0.095 | 0.109 | 0.144 | 0.279 |
| contact_rotated | 2.948 | 10.572 | 13.894 | 32.043 |
| collinear | 3.628 | 3.985 | 6.031 | 13.178 |
| symmetric | 0.444 | 0.364 | 0.985 | 0.622 |

## rtol=0.0001, uniform

| Configuration | Algebraic | Singlepoly | Multipoly | Nopoly |
|---|---:|---:|---:|---:|
| regular | 0.286 | 0.178 | 0.259 | 0.505 |
| contact | 2.542 | 0.864 | 1.162 | 2.737 |
| large | 2.896 | 0.775 | 1.003 | 2.400 |
| asymmetric | 2.186 | 0.339 | 0.460 | 1.442 |
| planet | 0.239 | 0.270 | 0.362 | 0.948 |
| far | 0.096 | 0.195 | 0.231 | 0.364 |
| contact_rotated | 2.889 | 0.906 | 1.098 | 2.878 |
| collinear | 3.026 | 0.644 | 0.778 | 1.959 |
| symmetric | 0.396 | 0.241 | 0.563 | 0.479 |

## rtol=0.0001, LD u=0.5

| Configuration | Algebraic | Singlepoly | Multipoly | Nopoly |
|---|---:|---:|---:|---:|
| regular | 0.861 | 0.183 | 0.265 | 0.448 |
| contact | 4.023 | 44.524 | 57.777 | 143.598 |
| large | 6.863 | 51.256 | 67.339 | 166.398 |
| asymmetric | 2.838 | 10.040 | 12.176 | 28.499 |
| planet | 0.232 | 0.401 | 0.541 | 1.209 |
| far | 0.113 | 0.200 | 0.237 | 0.335 |
| contact_rotated | 4.192 | 46.803 | 61.040 | 151.396 |
| collinear | 4.114 | 20.056 | 30.434 | 63.089 |
| symmetric | 0.887 | 1.556 | 4.518 | 2.892 |

