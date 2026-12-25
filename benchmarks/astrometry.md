# Astrometric kernel benchmark

Build the two executables separately with the same C++ compiler and optimization
settings. Set `BUILD` to the Release build directory and `VBM` to the directory
containing the VBMicrolensing 5.5 C++ library sources. These commands use a
static lcbinint build on Linux and GNU ld.

```sh
g++ -O3 -DNDEBUG -std=gnu++17 -Isrc -Iinclude $(gsl-config --cflags) \
    benchmarks/astrometry.cpp -L"$BUILD" -Wl,--start-group \
    -llcbinint_magnification -llcbinint_fused_gradient -llcbinint_lightcurve \
    -Wl,--end-group $(gsl-config --libs) -lquadmath -pthread -o "$BUILD/astro"
for method in Nopoly Singlepoly Multipoly
do
    g++ -O3 -DNDEBUG -std=gnu++17 -DBENCH_VBM -DVBM_METHOD="$method" \
        -I"$VBM" benchmarks/astrometry.cpp "$VBM/VBMicrolensingLibrary.cpp" \
        -o "$BUILD/astro-$method"
done
```

Run each executable on the same CPU with no arguments for timing or with
`--values` for per-epoch flux and centroid checks. The output uses the binary
centre of mass or the triple primary as the origin. Compare rows with
`partials=0` across libraries. The other lcbinint rows also compute all five
or eight geometry partials, including the radius derivative.

The timer covers one pass through all epochs after one warm-up pass, with the
median of nine passes reported in microseconds per epoch. Coordinates are
precomputed. Python, trajectory transforms, lens setup, CSV output and validity
checks are outside the timer. Both libraries use double-precision inputs,
fixed limb coefficients and nominal tolerances of 1e-4. Their error estimators
and stopping criteria differ. Cross-library differences measure agreement
and do not establish an absolute error bound.

## Binary and triple partials with image continuation

Run the first moments separately for each lens type and use the third
command for binary covariance.

```sh
"$BUILD/astro" --binary
"$BUILD/astro" --triple
"$BUILD/astro" --covariance
```

The baseline includes the earlier binary disk and angular optimizations
below. It predates triple image continuation, the revised quadrature
rules and the extra binary flux check. Both builds used the same inputs,
GCC 11, Release with `-O3`, AVX-512, one pinned core and no link-time
optimization. Times are medians in µs per epoch. Each pair alternated
which build ran first, with 51 pairs per binary mode and 25 for triples.
Each binary track has 129 epochs and each triple track has 41. The last
column gives the median percentage increase within a run when adding
all partials. It can differ from the ratio of the time columns.

| Lens and moment | Track | Prior values | Prior partials | Values | Partials | Extra |
|---|---|---:|---:|---:|---:|---:|
| Binary first | Smooth | 0.716 | 0.912 | 0.724 | 0.920 | 26.9% |
| Binary first | Peak | 5.202 | 6.496 | 5.188 | 6.411 | 23.5% |
| Binary first | Linear limb | 5.643 | 7.237 | 5.652 | 7.114 | 25.8% |
| Binary second | Smooth | 0.779 | 0.990 | 0.792 | 1.017 | 28.5% |
| Binary second | Peak | 5.397 | 6.856 | 5.390 | 6.758 | 25.0% |
| Binary second | Linear limb | 5.889 | 7.908 | 5.918 | 7.715 | 30.6% |
| Triple first | Smooth | 6.701 | 7.220 | 2.503 | 2.844 | 13.8% |
| Triple first | Peak | 174.381 | 215.186 | 167.224 | 184.532 | 10.3% |
| Triple first | Linear limb | 189.058 | 235.943 | 168.017 | 212.012 | 24.8% |

Summing the three track times before computing each run's ratio gives
median extra costs of 24.89% for binary first moments, 27.71% for
binary covariance and 19.40% for triple first moments. The corresponding
baseline results were 26.67%, 30.00% and 23.73%. Binary covariance with
limb darkening still exceeded 30% at the median (interquartile range
29.7–31.1%). Triple limb timings varied more (13.2–41.1%). The two
smooth binary tracks showed small increases in median times.

The triple limb track went from 20,202 to 11,596 samples for values
and from 34,484 to 23,184 with partials. On the uniform triple peak,
the corresponding counts went from 2,228 to 2,334 and from 3,348 to
3,160. Binary covariance partials used 3,624 samples at the uniform
peak and 3,576 with limb darkening, down from 3,656 and 3,592.

## Initial binary image covariance at `f01eadcc`

Run `"$BUILD/astro"` and `"$BUILD/astro" --covariance` to time first and second
moments respectively. The second command runs only the binary tracks. Each
pass starts with empty image seeds. Nearby epochs at fixed lens geometry
can reuse the previous images after clearance and root checks. The benefit
depends on the ordering and spacing of the source positions.

The table gives µs per epoch for 129 epochs per track. Each entry is the
median of 17 interleaved runs of the nine-pass protocol on one pinned core
with GCC 11, `-O3`, AVX-512 and no link-time optimization. The baseline uses
the benchmark and library from `84243fef`. Both moment columns include
flux and centroid. The second order column also includes all three independent
covariance components. Rows with partials include the five local derivatives
of every output.

| Binary track | Partials | Baseline | First order | Second order |
|---|---|---:|---:|---:|
| Smooth | No | 1.489 | 0.763 | 0.838 |
| Smooth | Yes | 1.769 | 1.092 | 1.267 |
| Peak | No | 6.183 | 4.968 | 5.428 |
| Peak | Yes | 8.037 | 7.508 | 8.125 |
| Linear limb | No | 6.328 | 5.853 | 6.006 |
| Linear limb | Yes | 9.564 | 8.793 | 10.269 |

Adding covariance to that first order calculation costs 2.6–9.8%
for values and 8.2–16.8% when already computing derivatives. Adding
derivatives to the second order calculation costs 50–71% on these tracks.

## Earlier binary partials before triple continuation

The baseline here includes the orbital continuation changes described
below. It was built immediately before changing the disk quadrature,
moment reductions and isolated angular sectors. Both builds used GCC 11
Release without link-time optimization, double precision and one pinned
AVX-512 core. The geometry, 129 epochs per track and tolerance of 1e-4
are identical. No worker threads were added.

Each time is a median in µs per epoch. Runs alternate the order of the two
builds. The first moment uses 17 runs and covariance uses 41 runs of the
nine-pass protocol above. The extra cost is the median of the within-run
ratios of time with partials to time for values alone, minus one. It can
differ from the ratio of the two time columns.

| Moment | Track | Prior values | Prior partials | Prior extra | Values | Partials | Extra |
|---|---|---:|---:|---:|---:|---:|---:|
| First | Smooth | 0.785 | 1.081 | 37.6% | 0.718 | 0.909 | 25.8% |
| First | Peak | 5.267 | 7.268 | 36.0% | 5.230 | 6.435 | 21.1% |
| First | Linear limb | 5.744 | 8.316 | 39.0% | 5.506 | 7.303 | 32.7% |
| Second | Smooth | 0.821 | 1.264 | 55.0% | 0.783 | 1.011 | 28.4% |
| Second | Peak | 5.471 | 8.152 | 48.7% | 5.408 | 6.873 | 26.7% |
| Second | Linear limb | 6.000 | 10.348 | 73.4% | 5.913 | 7.908 | 33.8% |

Summing the three track times within each run gives median extra costs
of 29.58% for first moments and 30.03% for covariance. For covariance
the per-track interquartile ranges were 20.0–29.4%, 25.1–27.6% and
33.2–34.3%. The first moment benchmark interleaves triple-lens calls.
Its peak and limb ratios were noisier, with interquartile ranges of
10.4–35.9% and 27.1–48.0%. These figures depend on the track and CPU.

With covariance, values and partials used 951/1023, 3874/3656 and
3866/3592 samples. The derivative path can use fewer samples because
it compares two rules on shared disk nodes and reuses angular rays.
Both peak tracks still switched to angular integration at 13 epochs.

## Earlier first order comparison with VBM at `84243fef`

All runs used the same pinned CPU core, GCC 11, `-O3`, and no link-time
optimization. AVX-512 was available. No worker threads were added. Each
lcbinint entry is the median of 15 runs of the protocol above. The VBM
column uses the lowest of three method medians (three runs per method).
All times are in µs per epoch. The last column compares the two value-only
calculations. VBM does not compute the partials in this benchmark.

| Lens | Case | Flux + centroid | Including partials | Extra cost | VBM 5.5 | VBM / lcbinint |
|---|---|---:|---:|---:|---:|---:|
| Binary | Smooth | 1.371 | 1.707 | 24.5% | 16.75 | 12.22 |
| Binary | Peak | 5.779 | 8.172 | 41.4% | 97.96 | 16.95 |
| Binary | Linear limb | 5.871 | 9.488 | 61.6% | 495.74 | 84.44 |
| Triple | Smooth | 6.696 | 7.276 | 8.7% | 180.20 | 26.91 |
| Triple | Peak | 185.596 | 215.874 | 16.3% | 333.36 | 1.80 |
| Triple | Linear limb | 187.354 | 235.929 | 25.9% | 2478.22 | 13.23 |

Multiplying the medians by 129 epochs per binary track and 41 per triple
track gives 17.25 ms for values and 21.32 ms with partials (+23.6%).
Triple lenses dominate this total. The per-run extra cost for the whole
suite had a median of 22.3% and an interquartile range of 13.0–28.5%.
The two binary peak tracks exceed 30% even using the table medians.

Across 387 binary and 123 triple epochs, the largest absolute centroid
component difference from any of the three VBM methods was below 6.18e-5
Einstein radii. The largest relative flux difference was below 6.81e-5.
These six fixed trajectories sample a specific geometry and tolerance.

## Accuracy audit

Run `python benchmarks/audit_astrometry.py` with the built package on the
Python import path. Check the extension path printed on the first line.
The script evaluates 11,313 configurations. Seed 45322 covers 5,163
random and trajectory samples with linear limb coefficients 0, 0.45 and 1.
Seeds 45323 through 45325 add 6,150 random configurations with coefficients
0.12 and 0.72. The script compares both value-only and differentiated
results at `tol=1e-4` against angular integration with all partials at
`tol=1e-5`. Any rejected reference or candidate fails the audit.

With and without the astrometric AVX-512 kernels, all configurations passed.
The largest component difference divided by one plus the absolute reference
component was below 6.07e-5, including all local derivatives. The largest
absolute centroid component differences were below 3.49e-6 Einstein radii
for values alone and 9.68e-8 with derivatives. The two routes share code,
especially near caustics. This checks consistency on a finite sample.
The regression suite also compares analytic derivatives with central
differences and checks finite-source centroids against VBM reference values.

Run `python benchmarks/audit_astrometry.py --covariance` for the 8,649
binary configurations in the same batches. The script checks all six
outputs and their local derivatives against the tighter angular calculation.
It also checks that the smallest covariance eigenvalue is at least
−1e-12 in squared Einstein radii. Both scalar and AVX-512 runs passed.
The largest absolute covariance component difference was below 1.60e-6
in squared Einstein radii for values alone and 6.10e-8 with partials.
The largest scaled difference across all outputs and partials was below
6.07e-5. Independent regression checks use a source disk quadrature and
a grid in the image plane.

The same 8,649 configurations were checked against the sum of the two
reported integration errors on AVX-512. At least one covariance component exceeded
that estimate in 23 value-only rows and 7 differentiated rows. At least
one covariance partial exceeded it in 32 differentiated rows. All three groups
passed the 1e-4 acceptance tolerance. Treat the estimates as numerical
diagnostics and use a tighter independent check
when a result is sensitive to a small change in a moment.

Run `python benchmarks/audit_astrometry.py --covariance-stress` for
28,000 additional binary disks from seeds 473851 and 573852. Both builds
passed all rows with and without derivatives. The largest scaled
difference was 8.79e-5, including all partials. Among the differentiated
rows, a covariance derivative discrepancy exceeded the sum of the reported
errors in 92 rows with AVX-512 and 120 with astrometric vectorization
disabled. This comparison shares the same angular solver.

A separate comparison used saved angular results from the previous build
at 1e-5, before changing either angular rule. Seed 2841223 covered linear
limb coefficients 0, 0.23, 0.45, 0.79 and 1. On AVX-512, all 12,000
binary covariance cases and 4,946 paired triple centroid cases passed at
1e-4 with and without partials. The largest scaled differences were
2.39e-5 and 1.83e-5 respectively. Four more triple cases had invalid
reference partials. Their validity flags at 1e-4 stayed the same across
builds. This comparison exposed a binary flux error in the previous
value-only disk rule. A regression now checks that case against a separate
24 by 48 source quadrature using point images.

## Contact audit

Run `python benchmarks/audit_astrometry.py --contacts`. The script constructs
source positions using a separate critical-curve quartic. It approaches an
axial cusp and a fold along the fold normal at offsets including 0.999, 1
and 1.001 source radii. The matrix spans mass ratios from 1e-6 to 0.1,
radii from 1e-5 to 0.01, and linear limb coefficients 0 and 0.45.

| Quantity | Accepted at 1e-4 | Angular at 1e-5 | Both accepted | Largest scaled difference |
|---|---:|---:|---:|---:|
| Covariance | 156/160 | 156/160 | 156 | 2.21e-10 |
| Covariance partials | 87/160 | 70/160 | 70 | 7.77e-7 |

The four unresolved values were at nominal fold contact. Among paired
rows, no component difference exceeded the sum of both estimated errors.
These estimates share the angular solver. They cannot certify accuracy.
At mass ratio 1e-6 the strict calculation accepted no tangent, leaving
the four accepted production tangents in that group without a comparison.
Always check both validity flags before using a derivative.

## CPU inference timing before the disk and angular derivative changes

Run `python benchmarks/astrometry_inference.py` with JAX x64 on CPU and
pin the process to a single core. To compare revisions, use this same
script with each build on the import path and check the printed extension
path. Each case times 11 synchronized calls after two warm-ups, passing
both the mass ratio and times to the compiled function. Times include the
trajectory, astrometric kernel and requested output transforms. Initial
compilation, curve construction and result checks are outside the timer.

The full calls return all model gradients and error estimates. The JAX
loss returns the sum of all covariance entries and its derivative with
respect to mass ratio. The moving case combines annual parallax and a
circular orbit. All cases use uniform brightness, 64-bit precision and
the default tolerance of 1e-4.

Median of five process medians, in µs per call, with GCC 11 Release,
JAX 0.6.2 and one pinned CPU core. The baseline is `f01eadcc`.

| Orbit | Epochs | Output | Baseline | Updated | Speedup |
|---|---:|---|---:|---:|---:|
| Static | 16 | JAX full | 393 | 107 | 3.67× |
| Static | 16 | JAX loss | 287 | 63 | 4.55× |
| Static | 16 | NumPy full | 283 | 252 | 1.12× |
| Static | 1024 | JAX full | 2361 | 2001 | 1.18× |
| Static | 1024 | JAX loss | 1571 | 1296 | 1.21× |
| Static | 1024 | NumPy full | 3034 | 2178 | 1.39× |
| Moving | 16 | JAX full | 667 | 393 | 1.69× |
| Moving | 16 | JAX loss | 608 | 282 | 2.16× |
| Moving | 16 | NumPy full | 136672 | 752 | 181.86× |
| Moving | 1024 | JAX full | 16379 | 5296 | 3.09× |
| Moving | 1024 | JAX loss | 13006 | 2299 | 5.66× |
| Moving | 1024 | NumPy full | 158020 | 5834 | 27.09× |

The large NumPy difference comes from compiling and reusing the JAX
trajectory and Jacobian on repeated calls. Orbital continuation depends
on separation steps and caustic clearance. The static kernel changed
little during that step. In 31 interleaved runs of `--covariance` its updated
value/partial medians in µs per epoch were 0.837/1.294 for smooth,
5.524/8.166 for peak, and 6.052/10.450 for linear limb darkening.

On the three 129-epoch tracks the corresponding value/partial node counts
were 951/1031, 3874/4543 and 3866/4647. On both peak tracks 13 epochs
needed angular integration with either setting. With limb darkening, 30
epochs took different numbers of nodes. These counts include attempted
disk rules and angular samples, and exclude the inner radial nodes.
