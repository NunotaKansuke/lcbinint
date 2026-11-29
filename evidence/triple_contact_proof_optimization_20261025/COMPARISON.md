# Algebraic work reduction: all three VBM methods

Milliseconds, medians across the same eight distinct source coordinates after geometry warmup; C++ kernel timer, atol=0. Full method settings, actual error checks, failures, paired before/after timings and source provenance are in REPORT.md. Before is the previous uniform/contact optimization implementation.

## rtol=0.001, uniform

| Configuration | Before | Algebraic | Singlepoly | Multipoly | Nopoly |
|---|---:|---:|---:|---:|---:|
| regular | 0.124 | 0.137 | 0.101 | 0.148 | 0.284 |
| contact | 1.558 | 1.668 | 0.432 | 0.802 | 1.337 |
| large | 2.353 | 2.301 | 0.555 | 0.516 | 1.261 |
| asymmetric | 1.422 | 1.431 | 0.173 | 0.237 | 0.561 |
| planet | 0.106 | 0.114 | 0.142 | 0.192 | 0.437 |
| far | 0.053 | 0.056 | 0.122 | 0.152 | 0.195 |
| contact_rotated | 1.557 | 1.717 | 0.423 | 0.567 | 1.389 |
| collinear | 1.615 | 1.691 | 0.310 | 0.446 | 1.098 |
| symmetric | 0.274 | 0.339 | 0.126 | 0.337 | 0.236 |

## rtol=0.001, LD u=0.5

| Configuration | Before | Algebraic | Singlepoly | Multipoly | Nopoly |
|---|---:|---:|---:|---:|---:|
| regular | 0.120 | 0.140 | 0.104 | 0.152 | 0.287 |
| contact | 1.974 | 1.867 | 10.041 | 11.981 | 29.810 |
| large | 2.924 | 2.333 | 10.587 | 15.161 | 35.835 |
| asymmetric | 1.523 | 1.484 | 2.141 | 2.724 | 6.262 |
| planet | 0.121 | 0.106 | 0.148 | 0.198 | 0.448 |
| far | 0.057 | 0.053 | 0.111 | 0.143 | 0.202 |
| contact_rotated | 2.370 | 1.725 | 11.132 | 13.002 | 34.553 |
| collinear | 2.791 | 1.812 | 5.206 | 5.444 | 15.226 |
| symmetric | 0.315 | 0.389 | 0.458 | 0.951 | 0.638 |

## rtol=0.0001, uniform

| Configuration | Before | Algebraic | Singlepoly | Multipoly | Nopoly |
|---|---:|---:|---:|---:|---:|
| regular | 0.133 | 0.131 | 0.206 | 0.259 | 0.439 |
| contact | 1.952 | 1.782 | 0.853 | 1.357 | 2.625 |
| large | 2.062 | 2.112 | 0.786 | 1.076 | 2.549 |
| asymmetric | 1.488 | 1.514 | 0.335 | 0.461 | 1.313 |
| planet | 0.157 | 0.151 | 0.267 | 0.389 | 0.871 |
| far | 0.078 | 0.082 | 0.184 | 0.230 | 0.389 |
| contact_rotated | 1.717 | 1.521 | 0.835 | 1.106 | 3.018 |
| collinear | 1.994 | 1.679 | 0.687 | 0.778 | 1.899 |
| symmetric | 0.447 | 0.333 | 0.292 | 0.565 | 0.494 |

## rtol=0.0001, LD u=0.5

| Configuration | Before | Algebraic | Singlepoly | Multipoly | Nopoly |
|---|---:|---:|---:|---:|---:|
| regular | 0.158 | 0.140 | 0.234 | 0.265 | 0.449 |
| contact | 2.816 | 2.266 | 42.975 | 55.719 | 145.027 |
| large | 4.818 | 4.351 | 51.693 | 68.074 | 165.628 |
| asymmetric | 1.825 | 1.978 | 9.723 | 12.140 | 29.910 |
| planet | 0.161 | 0.217 | 0.397 | 0.538 | 1.226 |
| far | 0.093 | 0.087 | 0.179 | 0.234 | 0.393 |
| contact_rotated | 2.318 | 2.532 | 46.013 | 61.126 | 154.319 |
| collinear | 2.423 | 2.850 | 20.420 | 25.492 | 69.055 |
| symmetric | 0.690 | 0.627 | 1.545 | 3.912 | 2.660 |

Nopoly has 16 nonfinite measured calls at the original exactly symmetric LD source, at both tolerances. Nearby fresh-coordinate values in this table are finite and within the requested tolerance. Failures are retained in summary.json.
