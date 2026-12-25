# Binary angular audit

See [point image recovery and gradient timings](IMAGE_RECOVERY.md) for the
independent image audit and paired benchmark results. The
[derivative audit](DERIVATIVES.md) covers method changes, contacts,
triple lenses and simultaneous source and lens motion.

Run `python moving.py --build BUILD_DIR --repeats 7` from this directory
against each native build to compare circular and Keplerian binary orbits.
The CSV reports median times for a public light-curve call with diagnostics
after one warm-up. Both modes use the same epochs and absolute and relative
tolerances of `1e-3`. The gradient time includes the value.

The ten curves cover sparse and dense sampling, close and wide binaries,
and a low mass ratio. The audit rejects unconverged values and missing
required image support. It compares both value paths with a same-build
`1e-7` run. The gradient difference is scaled by
`max(1, abs(reference))` per component on epochs marked valid in the
ordinary precision run. The tighter run can flag derivatives too, so this
is a sensitivity check. It does not certify the derivative error.

The [close peak audit](CLOSE_PEAK.md) checks the binary hexadecapole
gradient selector against tighter scalar differences.

The [peak gradient audit](PEAKS.md) measures narrow planetary images
and continued folds, with scalar difference checks for changed derivatives.

The [wide-sector benchmark](WIDE_SECTORS.md) measures the four longest
large-disk gradient calls and checks the subdivision change on two
additional grids.

The [ray counting and contact audit](RAY_AND_CONTACT.md) measures binary
root counting and checks triple angular derivatives against tighter scalar
differences, including a contact where the sign changed.

The [gradient tuning audit](GRADIENT_TUNING.md) compares the new binary
and triple kernels with `94fde481` and VBMicrolensing. The
[previous comparison](LENS_MATRIX.md) defines the timing protocol.

For the earlier 119-case comparison against VBMicrolensing and
`3f42f351`, see the [full light-curve benchmark](CURVES.md).
The [gradient benchmark](GRADIENTS.md) times magnification and all seven
parameter derivatives together against `6e39bff9`.
The [host comparison](HOSTS.md) separates CPU dispatch from libm costs
and includes commands for testing another machine.
The [SIMD tuning audit](TUNING.md) measures the next changes on
AVX-512 and AVX2 and documents the GCC profile-guided build experiment.

The two native builds use GCC 11.5, CMake Release, IPO off, JAX FFI on,
Python 3.10 and NumPy 2.2.6. The baseline is `0e436fa0`. The patched
version contains the angular panel check and radial arithmetic changes in
this commit. The SHA-256 digests of the native modules were
`993f44f477d621973bfd3d32db48d95658fd3b6941936c4a2fd8c4fe5fc3bcb3`
and `359745cd1557c8136bca781f232ce0301b609b2ab68ec6726373c214b38f0ce8`.

## Reproduction

Set `BUILD` to the CMake directory containing the Python package, `ARCHIVE`
to the external caustic data directory and `OUT` to an empty output directory.
Set `CPU` to an available logical CPU. The regression tests include the
failing geometry and can run without the archive.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c "$CPU" python3 benchmarks/binary_angular_audit/measure.py "$BUILD" "$ARCHIVE" --save "$OUT/values.npz"
taskset -c "$CPU" python3 benchmarks/binary_angular_audit/measure.py "$BUILD" "$ARCHIVE" --rtol 1e-6 --save "$OUT/strict.npz"
```

The script reports the hashes of both TSV files and applies the three
reference corrections by geometry ID. The input and correction digests were
`e79599e1365020aa4911f079bbafd4951bb2056dc21730b049fec2a6c241ec09`
and `15edcc514d0583be54c275c55b260f2485bcd95d749854730b61c620e3185df7`.

## Accuracy

At absolute tolerance 1e-12 and relative tolerance 1e-4, all 7,216 epochs
converged on both paths. The same 6,742 epochs had valid gradients before
and after. All returned gradient components were finite. The maximum
relative discrepancy between scalar and gradient-enabled magnification
fell from 1.0121e-4 to 9.8725e-7. The number of scalar results outside
1e-4 of the archived reference fell from one to zero.

At geometry 1277 the embedded angular rules agreed despite missing a narrow
feature. The scalar result was 1.90558398875 with estimated error 9.603e-6.
The revised result agrees with radial integration at 1.90539115045. The
regression suite also compares seven derivatives at three step sizes and
sweeps 2,400 nearby inputs. Against the stricter gradient-enabled path,
10 scalar discrepancies above 1e-5 became zero in that sweep.

The archive has limited precision. At relative tolerance 1e-6 both builds
differ from the archive by more than that tolerance in 15 uniform and 1,324
linear cases. For example, geometry 1363 has a saved value of 8914.55267,
while angular and radial integration give 8913.7286401 and 8913.7286405.
These discrepancies have not all been independently adjudicated. Comparing
two paths or tightening the tolerance checks consistency, and does not
establish an absolute accuracy guarantee.

## Timing

Each row of [timing.csv](timing.csv) is a fresh process pinned to one logical CPU
on an Intel Xeon Gold 6530. Each group times 3,608 public single-epoch
calls including Python dispatch and result construction, after 32 warmups.
Input preparation, model construction and result analysis are excluded.
The table gives median CPU milliseconds across eight runs per build at
relative tolerance 1e-4. Small changes on the uniform profile are within
the observed run-to-run variation.

| Linear coefficient | Output | Baseline | Patched |
| --- | --- | ---: | ---: |
| 0 | Value | 270.96 | 270.71 |
| 0 | Value and gradient | 529.95 | 526.50 |
| 0.5 | Value | 320.96 | 314.20 |
| 0.5 | Value and gradient | 703.17 | 690.18 |
