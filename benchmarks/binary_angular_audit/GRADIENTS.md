# Binary light curves with gradients

The native call `model(t, params, with_gradient=True)` returns magnification
and seven parameter derivatives together. Against `6e39bff9`, the median
of the [119 per-case speed ratios](gradients.csv) was **1.075**. Summing
one median per case gives **445.54 ms before and 431.35 ms after**
(3.2% less time). The largest gains came on smooth wings. The two
large_source cases improved by about 1%. All 119 medians decreased in
this run, although small changes can fall within shared-host variation.

| Linear limb coefficient | Cases | Baseline sum (ms) | Candidate sum (ms) | Median baseline / candidate |
| --- | ---: | ---: | ---: | ---: |
| 0 | 43 | 161.74 | 156.62 | 1.074 |
| 0.5 | 43 | 208.07 | 202.36 | 1.073 |
| 0.9 | 33 | 75.73 | 72.37 | 1.095 |

Both builds used the same [24 trajectories and tolerance settings](CURVES.md).
These ratios compare the two native builds. The earlier VBMicrolensing
comparison timed only magnification.
Repeating the native value-only timing with the same process order gave
262.76 ms before and 262.73 ms after, summed over the 119 medians.

## Numerical checks

For all 33,199 epochs, saved values and Jacobians agreed exactly across
builds. Both paths converged in value and agreed across builds on status,
support and certification flags. The same 541 epochs had unverified
gradients. A separate first-call comparison in shuffled case order also
agreed across builds. Comparing first calls to warmed calls in each build
showed roundoff in two large_source configurations, at most 3.56e-15 in
the derivatives.

On the [7,216 single-epoch caustic cases](README.md) all 16 arrays from
`measure.py` matched across builds. All magnifications converged, with
maximum relative discrepancy 9.25e-5 or less against the corrected
reference at relative tolerance 1e-4 and absolute tolerance 1e-12.
6,742 epochs had valid gradients. Agreement with the baseline checks
for regressions and does not establish derivative accuracy independently.

For those single-epoch cases, median total wall time over four runs per
build went from 1,238 to 1,219 ms with gradients and 587 to 594 ms for
values alone. The run ranges overlapped in both comparisons.

## Reproduction

Both builds used GCC 11.5, Release, IPO off, JAX FFI on, Python 3.10
and NumPy 2.2.6 on the same Xeon Gold 6530. Native module SHA-256 digests
were `023d269197e4553c1193ece82101d2a16ba13002f6a801ea997a93bc6b7aa8ef`
and `26448ab8f2218379fe246df481344824fc1b72935fb099b8b90c4283984b315a`.

Set BASE and BUILD to the respective CMake Python build directories and
OUT to an empty output directory. Set `CPU` to an available logical CPU.
Each process constructs the models and inputs outside the timing interval.
After one warmup per configuration,
five calls are timed using a monotonic wall clock. The per-case median
pools 25 calls per build. The extra scalar call runs outside the timer.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
bench=benchmarks/binary_angular_audit
for id in base1 build1 build2 base2 build3 base3 base4 build4 base5 build5
do
    case "$id" in
        base*) root="$BASE" ;;
        build*) root="$BUILD" ;;
    esac
    taskset -c "$CPU" python3 "$bench/curves.py" "$OUT/$id.npz" --build "$root" --gradient
done
taskset -c "$CPU" python3 "$bench/compare_curves.py" --gradient \
    --baseline "$OUT"/base[1-5].npz --candidate "$OUT"/build[1-5].npz \
    > "$OUT/gradients.csv"
```
