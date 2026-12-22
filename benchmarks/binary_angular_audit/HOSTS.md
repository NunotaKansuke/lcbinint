# Binary angular solver on CPUs without AVX-512

All measurements below ran on **rogue1**, Xeon Gold 6530, pinned to logical
CPU 49. They isolate software paths on one CPU. They do not measure MOAO
hardware, glibc 2.12 or the separate historical pure_cpp build.

The baseline is `a6777fbb`. To exercise dispatch as on AVX2 hardware, both
builds used scratch copies in which the check for AVX-512F was set to
false in the binary projection filter, angular limb rule and point-source
root solver. There was no global `-march=native` or fast math. GCC builds
on x86-64 now use four lanes for the projection on AVX2 + FMA, and four
lanes for limb samples on AVX2. Inconclusive projections and exceptional
limb samples still have scalar fallbacks. Both widths instantiate the
same projection arithmetic with implicit multiply-add contraction off.

## What accounted for the difference

On the baseline, sampling user cycles with perf on six tracks put over
40% in the scalar projection filter and its long-double arithmetic.
The new code also tabulates the first five levels of angular quadrature
panels. This removes repeated sine calls for the integration coordinates
while retaining standard library trigonometry for the actual ray angle.

[Six-track measurements](host_timings.csv) use the old-host GCC 10.5,
Boost 1.75 and GSL 2.7.1 toolchain with the same compiled solver objects
linked to two different runtimes. Each track contains 257 source positions
at absolute and relative tolerance 1e-4. The table sums the median times
per track. Each median uses five process medians, five timed evaluations
per process after warmup. The gradient call returns five native partials.
The work columns sum the solver's estimated evaluation counts.

| glibc | Call | Before (ms) | After (ms) | Speedup |
|---|---|---:|---:|---:|
| 2.17 | Value | 63.01 | 33.75 | 1.87× |
| 2.17 | Value and gradient | 93.11 | 54.26 | 1.72× |
| 2.34 | Value | 60.29 | 30.75 | 1.96× |
| 2.34 | Value and gradient | 89.17 | 50.26 | 1.77× |

The 2.17 runtime used its archived loader and matching libraries in
an isolated process, with a startup adapter for the newer host crt1.
The archived libm SHA-256 was
`2ff6a53615516bf6c6e9ae1df288221ecb73bbc5a61e4cbb38a777da3afb0b59`.
The 2.34 run used the system runtime. The 2.17 numbers include all
runtime differences. The table below separately replays libm calls
from one warm pass of the candidate on each runtime. Times are medians
of seven whole argument-array passes divided by the call count. They
include loop overhead. Calls inside shared dependencies are excluded.

| Function | Baseline calls | Candidate calls | 2.17 ns/call | 2.34 ns/call |
|---|---:|---:|---:|---:|
| sin | 53,160 | 360 | 5.40 | 4.43 |
| sincos | 113,190 | 112,882 | 28.31 | 8.03 |
| sincosl | 46,484 | 46,526 | 93.08 | 82.19 |
| hypot | 112,401 | 112,401 | 4.70 | 4.52 |

The largest per-call ratio was for sincos. Its replay difference amounts
to about 2.3 ms per six-track pass, well below the time saved by the
solver changes. Individual smooth wing tracks saw little benefit.

## Full curves and numerical checks

The [119 public API cases](host_curves.csv) used GCC 11.5, Release,
IPO off, glibc 2.34, one warmup and three timed calls in each of two
processes per build in ABBA order. The sum of medians went from
668.30 to 292.53 ms for values and 947.17 to 457.71 ms for values
and seven derivatives. Per-case median ratios were 1.07 and 1.11.
98 and 91 cases respectively had shorter medians. Most of the time
saved came from the expensive curves.

Across 33,199 epochs and the separate [7,216 caustic cases](README.md),
the candidate AVX2 results matched every saved numerical array and flag
from the baseline AVX-512 build. The native AVX-512 candidate also matched.
Every caustic value converged within 1e-4 of the archived reference.

Compared with the old scalar fallback, the vector enclosure can change
which projection is accepted. Gradient flags changed in both directions.
On full curves 71 became valid and 12 became unverified (600 to 541
unverified). On single epochs the counts were 23 and 9 (488 to 474).
For the 94 newly valid epochs a radial replay at relative tolerance 1e-9
gave 92 valid comparisons. Their largest component discrepancy scaled
by max(1, abs(reference)) was 1.01e-7 or less. For the remaining two
the radial replay did not converge. Five-point differences of angular
values at relative tolerance 1e-8 gave discrepancies below 1.3e-6 at
steps of 0.0003 and 0.0001 times the source radius, scaling time steps
by tE and limiting the mass ratio step scale to min(q, rho). Those two
checks share the angular solver and do not independently certify accuracy.
The cases are notebook_alpha180_rad at c=0.5, epoch index 217, and
archive geometry 1662.

## Measuring another machine

Use a fresh build directory on the target system with its usual compiler,
GSL and Boost. The timing executable has no tracing. The separate GNU/Linux
tracing executable wraps calls only in the diagnostic binary. Set CPU to
one available logical CPU and OUT to an existing results directory.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
hostname
getconf GNU_LIBC_VERSION
grep -m1 'model name' /proc/cpuinfo
cmake -S . -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DLCBININT_BUILD_PYTHON=OFF -DLCBININT_BUILD_TESTS=OFF
cmake --build "$BUILD" --target benchmark_binary_host benchmark_binary_libm -j2
grep '^CMAKE_CXX_COMPILER:' "$BUILD/CMakeCache.txt"
ldd "$BUILD/benchmark_binary_host"
taskset -c "$CPU" "$BUILD/benchmark_binary_host" 5 "$OUT/results.txt" > "$OUT/host.csv"
taskset -c "$CPU" "$BUILD/benchmark_binary_libm" 1 "$OUT/trace.txt" > "$OUT/libm.csv"
cmp "$OUT/results.txt" "$OUT/trace.txt"
```

For each track the result file contains 257 value rows followed by
257 gradient rows. Columns give magnification, the five partials (zero
on value rows), method, estimated work and availability of a reliable
local gradient or an angular error estimate. The last column precedes
the public fit-parameter error check. Use [curves.py](curves.py) for
the public gradient validity flag.
