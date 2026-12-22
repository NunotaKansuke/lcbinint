# Binary angular performance

Baseline `8b6767f3`, candidate in this commit. GCC 11.5, Release
(`-O3 -DNDEBUG`), IPO off, JAX FFI on, Xeon Gold 6530. The default
build dispatches at runtime. No global native CPU or fast-math flags were
added.

## Full Python light curves

Each row sums per-case median wall times for 119 configurations (33,199
epochs). Gradient calls include magnification and all seven derivatives.
The two builds used the same trajectories, tolerances, precision and
call sequence. The stress cases have no population weights.

| Dispatch | Call | Before (ms) | After (ms) | Cases faster |
|---|---|---:|---:|---:|
| [Default](paired.csv) | Value | 291.04 | 285.82 | 85 |
| Default | Gradient | 470.31 | 461.94 | 70 |
| [Forced AVX2](paired_avx2.csv) | Value | 332.47 | 332.50 | 65 |
| Forced AVX2 | Gradient | 515.82 | 513.28 | 65 |

The default aggregate time decreased by 1.8% in both modes. The median
case improved by about 0.5%. Many individual differences are within
shared-host timing noise. Retiming the two largest apparent regressions
in each mode (14 rounds of 13 calls) gave candidate times within 1% or
faster on all four. The equal-mass uniform-source value case went from
6.48 to 5.91 ms on that retest. The table retains the original measurements.

For the AVX2 check we forced the AVX-512F capability test to false in
the projection, limb and binary point solvers in both scratch builds,
as in [the host audit](HOSTS.md). Both builds ran on the same Xeon Gold 6530.

Run the following from the checkout with the two Python build directories
set in the environment. Set `CPU` to an available logical CPU. The AVX2
check used two rounds on a second logical CPU.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c "$CPU" python3 benchmarks/binary_angular_audit/paired.py \
  "$BASE" "$CANDIDATE" --rounds 6 --reps 5
```

Each build runs in its own interpreter, one at a time. The first build
alternates per round. Each round has one warm-up per case and mode,
followed by five calls. The timer excludes model construction, data
generation, interprocess communication and output checks. The script
checks the dtype, shape and bytes of all result arrays from `curves.py`
after each block, including flags and the Jacobian. Comparing matching
rounds matters because the two large-source cases already show up to
3.56e-15 in absolute Jacobian differences across call sequences.

The default native extensions had these SHA-256 digests in baseline and candidate order.

```text
d0bed012e3a9130cecb150764d50a0f8daaad01e3d96c73a6592ea9c89442d78
32b6068843b1ed0070239f1f3a5dd5dd393b024100e8658572dad25f7b493194
```

## Numerical checks

All paired result checks passed. The 16 arrays saved by `measure.py`
for the archived caustic cases also matched byte for byte. All 7,216
magnifications converged in each mode and stayed within relative error
1e-4 against the adjusted references. The existing gradient validity
flags remained true for 3,373 of 3,608 uniform and 3,369 of 3,608
limb-darkened samples. Matching these flags does not certify derivatives
at the other samples.

For 24,000 additional random projections (mt19937_64 seed 22261222,
separation 10^[-0.7,0.7], mass ratio 10^[-8,0], radius 10^[-7.4,-0.4],
including axis and near-axis sources), all vector root bounds matched
the baseline and the two widths agreed. The 17,666 successful vector
isolations had identical endpoints and seeds. Ambiguous signs still
trigger a retry using the original double-double chart and budget.

## Compiler experiment

The default implementation precomputes the dyadic projection directions,
unrolls the two eight-step halves of Bernstein subdivision on AVX-512,
and advances four pairs of radial Newton iterations in parallel. A batch
is committed only after all eight crossings converge in the correct order.
Quadrature accumulation remains sequential. The limb integrator stores
scalar components before the SIMD loops.

We also tried GCC profile-guided optimization (PGO). With the original
source, sampled cycles on the training tracks showed about 19% in an
out-of-line `std::complex<double>::imag()` clone. Disassembly of the
AVX-512 gradient sample loop showed seven call sites to this accessor.
The candidate has zero such calls. This matters when the compiler chooses
different inlining across CPU-specific functions.

The following **native kernel** times cover six tracks of 257 epochs,
with five native derivatives in gradient mode. One pinned CPU, four alternating
rounds, median of 11 calls after one warm-up, then median across rounds
and sum across tracks. PGO used these tracks for training, so its results
here diagnose the slowdown on the training workload.

| Build | Value before / after (ms) | Gradient before / after (ms) |
|---|---:|---:|
| Release | 31.903 / 29.608 | 53.345 / 52.354 |
| Release with PGO | 30.721 / 27.375 | 112.858 / 48.477 |

The PGO experiment compiled only `point_source_magnifier.cpp`,
`algebraic_boundary_autodiff.cpp` and `finite_source_magnifier.cpp`
using the Release include paths and flags plus
`-ffp-contract=off -fno-math-errno`. For each revision we compiled
with `-fprofile-generate=$PROFILE`, linked the three objects before the
regular static archives with the same profile flag, and ran
`benchmark_binary_host 1`. We then rebuilt the objects at the same paths
with `-fprofile-use=$PROFILE -fprofile-partial-training -Werror=missing-profile`
in place of the generation flag and relinked the benchmark and Python
module. We used separate empty profile directories for the two revisions.

In a separate 119-case run on one logical CPU (four rounds of five, logging
differences instead of aborting), the original Release build and the
PGO candidate took 284.31 vs 275.58 ms for value, and 464.54 vs
448.12 ms for gradient. This comparison combines source and build
changes. Against Release, the PGO candidate changed one magnification
in `equal_mass_ld0.5_tol0.0001` by 10 ULP (8.88e-15 absolute in the
saved arrays). All Jacobians and flags agreed. PGO remains an experiment.
The ordinary Release configuration retains the byte-for-byte checks.
