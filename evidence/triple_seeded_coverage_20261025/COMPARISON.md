# Algebraic work reduction: all three VBM methods

Milliseconds, medians across the same eight distinct source coordinates after geometry warmup; C++ kernel timer, atol=0. Full method settings, actual error checks, failures, paired before/after timings and source provenance are in REPORT.md. Before is the immediately preceding pair-transport/work-reuse optimization implementation.

## rtol=0.001, uniform

| Configuration | Before | Algebraic | Singlepoly | Multipoly | Nopoly |
|---|---:|---:|---:|---:|---:|
| regular | 0.128 | 0.148 | 0.138 | 0.208 | 0.257 |
| contact | 1.668 | 2.008 | 0.522 | 0.828 | 1.909 |
| large | 1.995 | 1.878 | 0.570 | 0.724 | 1.708 |
| asymmetric | 1.628 | 1.202 | 0.209 | 0.349 | 0.792 |
| planet | 0.112 | 0.115 | 0.207 | 0.284 | 0.603 |
| far | 0.075 | 0.071 | 0.155 | 0.153 | 0.196 |
| contact_rotated | 2.028 | 1.743 | 0.618 | 0.793 | 1.648 |
| collinear | 2.057 | 1.968 | 0.410 | 0.586 | 1.296 |
| symmetric | 0.299 | 0.200 | 0.168 | 0.336 | 0.292 |

## rtol=0.001, LD u=0.5

| Configuration | Before | Algebraic | Singlepoly | Multipoly | Nopoly |
|---|---:|---:|---:|---:|---:|
| regular | 0.167 | 0.163 | 0.126 | 0.200 | 0.258 |
| contact | 2.222 | 2.446 | 11.253 | 16.860 | 36.085 |
| large | 2.285 | 3.228 | 13.371 | 17.896 | 39.078 |
| asymmetric | 1.826 | 1.573 | 2.705 | 3.404 | 7.343 |
| planet | 0.119 | 0.112 | 0.177 | 0.220 | 0.636 |
| far | 0.075 | 0.073 | 0.148 | 0.194 | 0.278 |
| contact_rotated | 2.459 | 2.302 | 11.998 | 15.220 | 41.737 |
| collinear | 2.619 | 2.417 | 5.787 | 5.978 | 13.507 |
| symmetric | 0.319 | 0.160 | 0.406 | 1.331 | 0.700 |

## rtol=0.0001, uniform

| Configuration | Before | Algebraic | Singlepoly | Multipoly | Nopoly |
|---|---:|---:|---:|---:|---:|
| regular | 0.184 | 0.140 | 0.197 | 0.347 | 0.527 |
| contact | 2.109 | 2.009 | 1.233 | 1.631 | 3.693 |
| large | 2.482 | 2.578 | 1.078 | 1.480 | 3.476 |
| asymmetric | 1.808 | 1.293 | 0.463 | 0.649 | 1.628 |
| planet | 0.168 | 0.163 | 0.364 | 0.537 | 0.894 |
| far | 0.112 | 0.105 | 0.258 | 0.340 | 0.468 |
| contact_rotated | 2.078 | 1.988 | 1.088 | 1.574 | 2.756 |
| collinear | 1.907 | 1.691 | 0.885 | 1.136 | 2.247 |
| symmetric | 0.428 | 0.188 | 0.334 | 0.625 | 0.468 |

## rtol=0.0001, LD u=0.5

| Configuration | Before | Algebraic | Singlepoly | Multipoly | Nopoly |
|---|---:|---:|---:|---:|---:|
| regular | 0.173 | 0.147 | 0.251 | 0.388 | 0.630 |
| contact | 2.859 | 2.983 | 49.615 | 76.840 | 177.620 |
| large | 4.836 | 5.037 | 63.680 | 88.793 | 187.795 |
| asymmetric | 2.389 | 1.875 | 12.178 | 17.177 | 34.860 |
| planet | 0.220 | 0.194 | 0.582 | 0.791 | 1.469 |
| far | 0.105 | 0.114 | 0.206 | 0.343 | 0.491 |
| contact_rotated | 2.569 | 2.857 | 56.650 | 77.064 | 181.646 |
| collinear | 3.074 | 2.404 | 25.532 | 36.835 | 84.248 |
| symmetric | 0.794 | 0.304 | 2.182 | 5.351 | 3.495 |

Nopoly has 16 nonfinite measured calls at the original exactly symmetric LD source, at both tolerances. Nearby fresh-coordinate values in this table are finite and within the requested tolerance. Failures are retained in summary.json.
