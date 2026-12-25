# `lcbinint`

`lcbinint` is a Python package with a C++ core for binary-lens microlensing
magnification and light-curve calculations.

The original `lcbinint` code was developed by Takahiro Sumi.  This package is a
modernized Python/C++ implementation. Its API design, validation strategy, and
performance-oriented development are strongly informed by
[VBMicrolensing](https://github.com/valboz/VBMicrolensing/tree/main).

This is an early developer release.  The Python API is intended to provide
lightweight, reusable callables for repeated model evaluation.

## Algebraic-boundary route

Single-source binary curves, including circular and Kepler lens orbits, use
a shared C++ controller for values and optional gradients. It checks whether
local approximations meet the requested accuracy before integrating the
images of the source disk. Static geometries can reuse caustic information
for the hexadecapole test. With varying projected separation, the angular
route goes directly from the local point and quadrupole checks to integration.
Uniform and linear limb darkening are supported. The result reports numerical
convergence, support coverage and gradient usability separately.

The implementation lives in `src/lcbinint/magnification/algebraic_boundary/`;
its private `tangent/` kernel is compiled directly, without generated source
overlays. Historical development records are kept separately under `evidence/`
and `docs/`; they do not define the current API.
Finite value and gradient candidates are returned even when diagnostic flags
are false. A missing finite numerical candidate raises an explicit error rather
than returning NaN or an invented replacement.

See the [final backend and validation report](evidence/backend_cleanup_20261018/REPORT.md)
and the [value/gradient comparison notebook](example/compare-vbm/lcbinint_vbm_light_curve_comparison.ipynb).

## Documentation

Start with the example-led [Python documentation](docs/python/readme.md).
The calculations and their plots are kept in separate copy/paste-ready code
blocks. Numerical notes and validation remain indexed in
[docs/README.md](docs/README.md).

Features:

- point-source and finite-source binary-lens magnification
- inverse-ray finite-source integration with Cartesian and polar grids
- linear limb darkening
- reusable light-curve callables
- annual and terrestrial parallax
- circular and Keplerian lens orbital motion
- calibrated finite-source resolution with error-guided Cartesian correction

## Developer Install

Requirements:

- C++17 compiler
- CMake >= 3.16
- Python >= 3.9
- GSL development headers/libraries
- `pybind11`, `numpy`, `scikit-build-core`
- `jax` when building with the default `LCBININT_ENABLE_JAX_FFI=ON`

Set `GSL_ROOT` if GSL is not installed system-wide.

```sh
git clone https://github.com/NunotaKansuke/lcbinint.git
cd lcbinint

python -m pip install -U pip
python -m pip install -e ".[test]"
```

Install `.[jax]` for differentiable evaluation or `.[inference]` for the
JAX/NumPyro inference diagnostics. See
[Automatic differentiation with JAX](docs/python/AutomaticDifferentiation.md)
for supported models, gradient semantics, caustic behavior, and HMC guidance.

If GSL is installed in a custom prefix:

```sh
GSL_ROOT=/path/to/gsl python -m pip install -e ".[test]"
```

You can also build directly with CMake:

```sh
GSL_ROOT=/path/to/gsl cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

To build without the experimental JAX FFI handler, disable it explicitly:

```sh
GSL_ROOT=/path/to/gsl cmake -S . -B build -DLCBININT_ENABLE_JAX_FFI=OFF
```

Run the Python regression tests against the in-tree build:

```sh
PYTHONPATH=build python -m pytest -q
```

`VBMicrolensing` is used by several comparison tests and diagnostics.

## Quick Use

```python
import numpy as np
import lcbinint

times = np.linspace(-0.5, 0.5, 200)
params = {
    "t0": 0.0,
    "tE": 1.0,
    "u0": -0.01,
    "alpha": 0.5,
    "s": 0.95,
    "q": 1.0e-2,
    "rho": 5.0e-3,
}

lc = lcbinint.LightCurve(
    options=lcbinint.Options(
        coordinates="vbm",
        nbin="auto",  # default; pass a positive integer for a fixed grid
    ),
    limb_darkening=lcbinint.LimbDarkening.linear(0.5),
)

result = lc(times, params)
mag = result.magnifications
```

For a single source behind a binary or triple lens,
[`lc.astrometry`](docs/python/BinaryLenses.md#astrometric-microlensing)
returns magnification, the unresolved image centroid, and its shift from the
unlensed source in Einstein-radius units. Use `with_gradient=True` to
differentiate all three quantities in the same call.

```python
astro = lc.astrometry(times, params, with_gradient=True)
shift = astro.shift[astro.value_converged]
d_shift = astro.shift_gradients[astro.gradient_valid]
```

For a binary lens, add `moment_order=2` to include the
[image covariance](docs/python/BinaryLenses.md#binary-image-covariance)
in squared Einstein-radius units. With gradients enabled, use
`astro.covariance_gradients` for its parameter derivatives.

A single-source binary `LightCurve` uses the
algebraic-boundary backend by default, with or without gradients. Models
outside that backend's supported scope keep the standard router. To request
the standard router explicitly for a supported binary, set
`finite_source_backend="default"` in `Options`.

Native single-source binary models in VBM or center-of-mass coordinates
default to fixed-angle integration for both values and gradients. Set
`binary_integration_chart="radial"` in `Options` to select the radial solver.
For caustic contacts inspect `value_converged` and `gradient_valid` separately.
The native angular gradient checks run on both ordinary and diagnostic calls.
Use `with_diagnostics=True` to inspect `gradient_stop` for any rejected row.
A transverse fold crossing can pass even when the disk contains a caustic.
A finite gradient at an unresolved tangency is only a candidate.
[Angular integration and diagnostics](experiments/binary-boundary-gradient/README.md)

Request values and gradients through the same call. The result always carries
per-epoch status; gradient columns are named in `gradient_parameters`:

```python
import jax
import jax.numpy as jnp
import lcbinint

jax.config.update("jax_enable_x64", True)

times = jnp.linspace(-0.5, 0.5, 200)
curve = lcbinint.LightCurve()
result = curve(times, params)
mag = result.magnifications
gradient_result = curve(times, params, with_gradient=True)
gradient = gradient_result.gradients
gradient_parameters = gradient_result.gradient_parameters
diagnostic_result = curve(times, params, with_diagnostics=True)

def loss(u0):
    active = dict(params)
    active["u0"] = u0
    return jnp.sum(curve(times, active).magnifications)

value, derivative = jax.jit(jax.value_and_grad(loss))(params["u0"])
```

The ordinary call always returns its finite magnification estimates and the
per-epoch value status. Detailed backend diagnostics are opt-in through
`with_diagnostics=True` on the same call. A requested gradient call returns
the computed candidate for every epoch; `gradient_valid` separately reports
whether the candidate passed the backend's reliability checks. The
algebraic-boundary route raises an explicit error if its analytic pass has no
finite candidate. The standard router can compute a finite-difference
candidate from its value route. Diagnostics never replace a candidate
with zero or `None`.

`curve.info(...)` remains a compatibility alias and keeps detailed diagnostics
enabled by default for existing callers; new code can request them through
`curve(..., with_diagnostics=True)` on the ordinary call. The likelihood batch
supports the native Gaussian and Student-t distributions and
fit, sample, and Gaussian marginalize flux modes; its JAX arrays remain
differentiable through both the magnification and analytic flux fit. Batched
likelihood and `magnification_batch` currently use the standard router, so
construct those curves with `finite_source_backend="default"`.

The same callable can be used directly inside a NumPyro model. For HMC/NUTS,
enable JAX 64-bit mode before constructing the curve and standardize physical
parameters (or use a suitable dense mass matrix); caustic-crossing likelihoods
can have very different curvature along and normal to a fold.
Binary seven-parameter and Triple ten-parameter gradient/HMC diagnostics are
available under `tests/diagnostics/jax_ir`. For Triple fits, initializing the
trajectory parameters before releasing all lens-geometry parameters is much
more efficient than starting a fully coupled ten-dimensional NUTS run.

`Options(jax=True)` covers single- and binary-source finite-source light
curves for both binary and triple lenses, including the existing coordinate
conventions and limb-darkening coefficients. Annual, terrestrial, and
space-site parallax, binary-lens circular/Kepler orbital motion, and all
single- or binary-source xallarap parameterizations use the same entry point.
Parameters may be JAX tracers inside a dictionary. Higher-order trajectories
currently require VBM-compatible coordinates. Models outside algebraic-boundary
support use the standard router automatically.

Physical model choices are separate from numerical options:

```python
model = lcbinint.Model(
    parallax=True,
    terrestrial=True,
    orbital_motion="kepler",
    sky=lcbinint.obs.SkyCoord(270.0, -30.0),
    t_ref=2459000.0,
)
lc = lcbinint.LightCurve(
    model=model,
    site=lcbinint.obs.Site("ground", -29.0, 70.7),
    options=lcbinint.Options(nbin="auto"),
)
```

For joint ground/space fits, pass that same `model` to each curve and give
each curve its own site. `terrestrial=True` affects only the ground curve:

```python
ground = lcbinint.LightCurve(model=model, site=lcbinint.obs.Site("ground", -29.0, 70.7))
space = lcbinint.LightCurve(model=model, site=lcbinint.obs.Site("space", satellite_table))
```

`Model` selects physical terms; `Options` controls numerical evaluation.

For a direct finite-source binary-lens evaluation in lens-plane coordinates,
use the low-level API:

```python
amplification = lcbinint.binary_ray_shooting(
    x, y, s=1.2, q=0.05, rho=0.01,
    options=lcbinint.Options(inverse_ray_grid="polar"),
)
```

It corresponds to VBMicrolensing's `BinaryMag2`: `x` and `y` are
center-of-mass source coordinates and `rho` must be positive.
The signature is unchanged for differentiable execution:

```python
amplification = lcbinint.binary_ray_shooting(
    x, y, s=1.2, q=0.05, rho=0.01,
    options=lcbinint.Options(jax=True),
)
derivative = jax.grad(
    lambda active_x: lcbinint.binary_ray_shooting(
        active_x, y, s=1.2, q=0.05, rho=0.01, jax=True,
    )
)(x)
```

An explicit `jax=True` or `jax=False` takes precedence over
`Options(jax=...)`, just as it does for `LightCurve`.

When the standard router is selected, `nbin="auto"` chooses its binary
finite-source inverse-ray grid and resolution
per source position from the frozen empirical law, rounds the continuous
prediction upward, and evaluates that grid once. The embedded area indicator
remains diagnostic only; it does not change the selected `nbin`. Fixed integer
`nbin` is also one-shot. The calibration experiment and frozen artifacts are
documented in
[`docs/finite-source-auto-calibration.md`](docs/finite-source-auto-calibration.md).

For repeated standard-router native evaluations of one fixed binary parameter vector and the same epoch array, build and retain a specialized execution plan once:

```python
standard_lc = lcbinint.LightCurve(
    options=lcbinint.Options(
        coordinates="vbm",
        nbin="auto",
        finite_source_backend="default",
    ),
    limb_darkening=lcbinint.LimbDarkening.linear(0.5),
)
report = standard_lc.warmup(times, params)
mag = standard_lc(times, params)  # automatically reuses the plan
```

The plan is exact-keyed; changed times, parameters, options, or limb darkening
use ordinary automatic evaluation. See
[`docs/python/LightCurves.md`](docs/python/LightCurves.md#warm-up-a-fixed-binary-light-curve)
for the supported backend and report details.

`LightCurve.info(...)` reports the selected method, convergence state, and
numerical error diagnostics. `lcbinint` never imports or dispatches to an external
solver. Numerical conventions and limits are summarized in
[`docs/numerical-methods.md`](docs/numerical-methods.md).

Inference engines can evaluate independent parameter rows without changing
the scalar API:

```python
rows = [params_a, params_b, params_c]  # dict or lcbinint.Parameters
standard_lc = lcbinint.LightCurve(
    options=lcbinint.Options(finite_source_backend="default"),
)
magnifications = standard_lc.magnification_batch(times, rows)
# shape: (len(rows), len(times))
```

For native single- and binary-source models this is one GIL-free call and
writes directly to a row-major output matrix. With `jax=True`, the same method
returns a row-major JAX array and vmaps rows with a common parameter structure;
its values remain differentiable.

The moasarc adapter also uses `lcbinint`'s internal fused likelihood entry point.
It streams one reusable epoch row through magnification, source/blend flux
solving, and Gaussian or Student-t likelihood evaluation, avoiding the full
walker-by-epoch matrix while leaving the scalar LightCurve API unchanged.
The fused path supports binary sources as well as Gaussian/Student-t and
fit/sample/marginalized flux modes.

Annual parallax requires `Model(parallax=True, ...)`, `t_ref`, and a sky
position supplied on the model or in the per-call parameters.
Terrestrial parallax additionally requires `terrestrial=True` and an explicit
ground `lcbinint.obs.Site("ground", lat, lon)`; merely passing non-zero `piEN`/`piEE`
does not activate parallax. For a space observatory, pass `Site("space", table)`, with table columns
`(JD, RA_deg, Dec_deg, distance_AU)`.
For a known observation window, `Options(t_lim=(start, stop))` keeps only the
interpolation-safe Earth and spacecraft ephemeris rows required by that
interval. This substantially reduces JAX compiler constants while preserving
the values and gradients inside the window; epochs outside it are rejected.

## Diagnostics

Optional diagnostic checks:

```sh
PYTHONPATH=build python tests/diagnostics/polar_cartesian_mode_sweep.py --random 10 --points-per-case 4
```

An executed VBM comparison notebook is included at
`example/compare-vbm/lcbinint_vbm_light_curve_comparison.ipynb`.

Runnable examples are grouped by purpose:

- `example/light-curve/`: reusable callables, diagnostics, and parallax
- `example/compare-vbm/`: binary/triple accuracy and timing comparisons
- `example/image-plane/`: caustics, critical curves, and image positions
- `example/kepler-lom/`: Kepler orbital-motion reference epochs

API details may change before the first stable package release.
