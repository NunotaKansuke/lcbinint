# Binary and triple light curves

The [timing matrix](lens_matrix.csv) compares the default Release build with
`a7e9474b` on a Xeon Gold 6530. The median extra cost of a gradient was
below 30% in both sets. The sums exceeded that target.

| Lens | Cases | Old value → new (ms) | Old gradient → new (ms) | Median overhead | Sum overhead | Cases ≤30% |
|---|---:|---:|---:|---:|---:|---:|
| Binary | 119 | 281.89 → 284.51 | 461.90 → 464.62 | 27.9% | 63.3% | 61 |
| Triple | 23 | 103.67 → 45.22 | 123.75 → 64.37 | 13.1% | 42.4% | 13 |

Triple cases 0467 and 0515 account for most of the savings. Both have a
dominant companion. A second, bounded caustic clearance query in a companion
frame lets the original lens use its validated hexadecapole approximation
early. The two gradient calls fell from 22.14 and 38.13 ms to 0.26 and
0.29 ms. Removing this shared work increased the percentage overhead even
though both calls became faster. Limb-darkened contacts 0940 and 1070
still cost 3.9 and 5.0 ms extra. In 0514 the value path returns a bounded
unit magnification in 0.007 ms, while the gradient takes 0.238 ms.

The binary changes batch additional ray crossings and reuse an endpoint
reciprocal. The two full-matrix rounds show a small slowdown of 0.9% for
values and 0.6% for gradients. Large and broad sources with limb coefficient
0.5 account for 36.9 ms of the 180.1 ms overhead.

We repeated the binary measurements using [paired.py](paired.py) on
a second logical CPU with six alternating rounds of five calls per case and build.
The wall-time sums were 280.90 → 280.11 ms for value and 459.88 → 459.20 ms
for gradient. Median gradient overhead was 29.5%, and 61 cases met the
target. The sign of the small timing difference changed between runs.
There is no clear overall binary speed gain over the previous revision.

## VBMicrolensing comparison

Each ratio is VBM value time divided by the indicated native time. The
table reports medians across cases, with native wins in parentheses.

| Comparison | Cases | Value | Value with gradient |
|---|---:|---:|---:|
| Binary, all | 119 | 4.83× (116) | 3.88× (105) |
| Binary, both values agree with VBM | 115 | 4.76× (112) | 3.50× (101) |
| Triple, Singlepoly passes | 7 | 1.93× (5) | 1.15× (4) |
| Triple, Multipoly passes | 13 | 3.60× (10) | 3.37× (8) |
| Triple, Nopoly passes | 12 | 3.65× (11) | 3.01× (10) |
| Triple, fastest passing VBM method per case | 15 | 4.40× (11) | 4.11× (10) |

For the binary value call VBM won on the three low-q tracks at 1e-4.
The fastest passing VBM method won on triple cases 0024, 0054, 0499 and
0514. Eight triple tracks lack a passing comparison, including trajectories
with incomplete references. VBM failures are recorded separately.

## Regression checks

* The first measured value, gradient, convergence, status, support and
  gradient validity arrays matched across both builds and both runs on
  33,199 binary and 125 triple epochs. Later repetitions within each run
  were checked at 1e-12 absolute and relative tolerance. All values converged.
  The same 541 binary gradients remained unverified. All 125 triple gradients
  passed the existing validity check. These checks establish reproducibility.
  Independent gradient accuracy needs separate derivative references.
* A test build with the AVX-512 capability checks disabled in the
  binary point, projection and limb kernels reproduced all saved binary
  arrays using AVX2 on the same processor.
* Four binary tracks had 52 epochs with differences beyond the relative
  tolerance against VBM. They matched the [annulus audit](annulus.csv)
  index set. Relative to its 128-node reconstruction both native paths
  were within 0.00264 times the tolerance. The built-in VBM limb rule
  exceeded it on all 52. The reconstruction uses VBM uniform disks.
* [measure.py](measure.py) reproduced the baseline arrays for 7,216
  single-epoch binary caustic probes. All values were within the requested
  1e-4 relative tolerance. 6,742 gradients passed the validity checks.
* An additional triple stress test gave byte-identical JSON for 1,768
  tracks and 7,720 epochs with both builds. Run
  `bench stress BUILD CASES_JSON OUTPUT` for each build and compare the files.
  The external stress dataset includes the timing cases. The timing
  matrix itself uses only the inputs in this repository.

## How to reproduce the timing matrix

Run [lens_matrix.py](lens_matrix.py) from the project root. Use separate
Release Python build directories for `BASE` (a7e9474b) and `CANDIDATE`.
Both runs used GCC 11.5, `-O3 -DNDEBUG`, IPO off and JAX FFI on, with
the default runtime CPU dispatch. The VBM version was 5.5. Set `OUT` to
an empty working directory and `CPU` to an available logical CPU.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
bench() { taskset -c "$CPU" python3 benchmarks/binary_angular_audit/lens_matrix.py "$@"; }
bench vbm "$OUT/vbm.jsonl"
bench native "$BASE" "$OUT/A1"
bench native "$CANDIDATE" "$OUT/B1"
bench native "$CANDIDATE" "$OUT/B2"
bench native "$BASE" "$OUT/A2"
bench combine "$OUT/old" "$OUT/A1" "$OUT/A2"
bench combine "$OUT/new" "$OUT/B1" "$OUT/B2"
bench report "$OUT/old" "$OUT/new" "$OUT/vbm.jsonl" > "$OUT/lens_matrix.csv"
```

Each call covers an entire public light curve, including output allocation.
Construction, preparation of parameters and validation are outside the timer.
Each mode has two warm-ups and seven measured calls per process. Native
calls alternate the order of value and gradient. We pool the two native
rounds and take the median thread CPU time for each case and mode.
The native gradient call includes magnification and all seven binary or ten
triple parameter derivatives. VBM computes magnification only. Case weights
in the median are equal. The sum uses each case's actual duration.
Neither statistic models a survey population.

The [binary inputs](curves.py) use the angular chart and equal absolute
and relative tolerances. Both engines use the same limb coefficient and
trajectory. Agreement requires every timed VBM value to be within the
relative tolerance of both saved native values. The [triple inputs](../../evidence/triple_final_vbm_speed_20261029/inputs)
use zero absolute tolerance. Each method runs in a separate process with a
10 second CPU limit. The [reference values](../../evidence/triple_final_vbm_speed_20261029/references.json)
are numerical comparisons, some derived from tighter VBM solves.
A pass requires complete coverage and agreement with every reference
within the requested relative tolerance for both native modes and every
timed VBM call. Partial coverage, disagreements, invalid outputs, timeouts
(exit -24) and crashes (exit -6 or -11) stay in the CSV and are excluded
from qualified speed ratios. For the fastest-method comparison take the
smallest passing VBM median per unique triple case.
