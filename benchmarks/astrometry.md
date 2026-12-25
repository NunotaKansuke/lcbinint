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

## Example measurement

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
component was below 7.01e-5, including all local derivatives. The largest
absolute centroid component differences were below 3.49e-6 Einstein radii
for values alone and 8.81e-8 with derivatives. The two routes share code,
especially near caustics. This checks consistency on a finite sample.
The regression suite also compares analytic derivatives with central
differences and checks finite-source centroids against VBM reference values.
