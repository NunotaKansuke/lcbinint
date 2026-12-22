# Binary light-curve comparison

The baseline is `3f42f351`. The candidate in this commit updates the five
binary roots together on GCC x86-64 CPUs with AVX-512F. It retains the
scalar Newton solver for other platforms and difficult iterations. A second
level of bounding boxes accelerates caustic distance queries on all CPUs.

[Per-case results](curves.csv) cover 24 trajectories and 119 configurations
(33,199 epochs). Each speed ratio divides the comparison time by the
candidate time. Medians give equal weight to each configuration. This is a
stress sample with different epoch counts, not a population model.

| Absolute and relative tolerance | Cases | Median baseline / candidate | Median VBM / candidate | Faster than VBM |
| --- | ---: | ---: | ---: | ---: |
| 1e-3 | 42 | 1.25 | 3.81 | 42 |
| 1e-4 | 62 | 1.27 | 7.63 | 59 |
| 1e-5 | 15 | 1.40 | 4.21 | 15 |
| All | 119 | 1.27 | 4.78 | 116 |

The candidate cut median per-case time by 21.6%. Summing one median time
per case gives 298.55 ms before and 262.86 ms after, a 12.0% reduction.
118 of 119 medians decreased. The 31-epoch shuffled sequence at c=0.9 and
tolerance 1e-3 took 71.7 instead of 70.3 microseconds. Small differences
on this shared host should be treated as timing noise. VBM was quicker
on all three limb profiles of the low_q trajectory at 1e-4. The candidate
took about 0.45 ms there and VBM took 0.32–0.33 ms.

The first 20 rows reproduce the ten 401-epoch trajectories in the original
comparison at c=0 and 0.5 and tolerance 1e-4. The new rows include close,
wide, resonant and equal-mass lenses, mass ratios from 1e-6 to 10, wings,
high magnification, an on-axis crossing and sparse or shuffled observations.
Only the first five additional trajectories use 1e-5. At 1e-4 the 24
uniform and 24 c=0.5 cases give median speed ratios to VBM of 5.74 and
18.44 respectively. The 14 c=0.9 cases use only the additional trajectories.

## Numerical checks

Every native value converged. All saved native values, seven-component
gradients and recorded flags matched the baseline exactly. The same 541
epochs had unverified gradients in both builds. The separate 7,216
single-epoch caustic cases in [the previous audit](README.md) also matched
the baseline exactly for the arrays saved by `measure.py`. Their timings
changed by less than 1.5% in either direction over four runs per build.
The speedups above apply to full trajectories.

52 epochs in four configurations exceeded the requested relative tolerance
in the pairwise comparison. Excluding all four curves gives a median
VBM / candidate ratio of 4.64 over the remaining 115 configurations.
For each discrepant epoch, [the annulus check](annulus.csv) integrates
VBM uniform disks at tolerance 1e-7 using the identity in
[the archived reference code](../../evidence/holonomic/lightcurve_matrix_20261015/reference.py).
It bypasses VBM's built-in limb darkening. The largest relative change
from 64 to 128 nodes was 1.04e-5. Against the 128-node integral all 52
candidate values were within the requested tolerance (maximum relative
difference 2.64e-6). All 52 direct VBM values were outside it. The check
shares VBM's uniform-disk implementation and covers only the discrepancies.
It does not certify absolute errors or derivatives.

## Reproduction

Both Release builds used GCC 11.5, IPO off, JAX FFI on, Python 3.10,
NumPy 2.2.6, and the same Xeon Gold 6530 host. VBM was version 5.5.
The public value-only calls used prebuilt inputs and models on one logical
CPU. Each fresh process warmed up once per case and timed five calls
with a monotonic wall clock. The native median pools five processes
(25 calls per case). VBM used one process (five calls per case).
Gradients were collected outside the timing interval. Native module
SHA-256 digests were
`359745cd1557c8136bca781f232ce0301b609b2ab68ec6726373c214b38f0ce8`
and `023d269197e4553c1193ece82101d2a16ba13002f6a801ea997a93bc6b7aa8ef`.

Set BASE and BUILD to the respective CMake Python build directories
and OUT to a fresh output directory. Set `CPU` to an available logical CPU.
Run from this checkout.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
bench=benchmarks/binary_angular_audit
for id in base1 vbm base2 build1 build2 base3 build3 base4 base5 build4 build5
do
    case "$id" in
        base*) set -- --build "$BASE" ;;
        build*) set -- --build "$BUILD" ;;
        vbm) set -- --vbm ;;
    esac
    taskset -c "$CPU" python3 "$bench/curves.py" "$OUT/$id.npz" "$@"
done
taskset -c "$CPU" python3 "$bench/compare_curves.py" \
    --baseline "$OUT"/base[1-5].npz --candidate "$OUT"/build[1-5].npz \
    --vbm "$OUT/vbm.npz" --annulus "$OUT/annulus.csv" > "$OUT/curves.csv"
```
