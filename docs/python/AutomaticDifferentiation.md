# Automatic differentiation with JAX

`lcbinint` uses one light-curve call for values and gradients. Every call
returns a `LightCurveInfo` containing magnifications and per-epoch status;
`with_gradient=True` adds a gradient matrix and a validity flag. JAX
transformations of `result.magnifications` remain available when fitting code
needs them.

## Public options and dispatch

`lcbinint.Options` is a Python proxy around the native numerical options. Its
`jax` selector remains available for JAX-specific execution features, but a
user does not need to select a separate value or gradient API. Concrete calls
use the configured value route; traced JAX inputs select the differentiable
execution internally. `with_gradient=True` requests a gradient through the
same `LightCurve` call. The low-level `binary_ray_shooting()` keeps its own
JAX selector because it is a separate low-level operation.

Single-source binary curves select algebraic boundary for both values and
gradients. For xallarap the automatic selection requires VBM coordinates,
a finite-source model and uniform or linear limb darkening. All four source
orbit modes can be combined with annual and satellite parallax and with
static, circular or Keplerian lens geometry. The native path differentiates
the integral with respect to the local source and lens coordinates and
maps these derivatives through the trajectory Jacobian. The latter uses
JAX with 64-bit precision. Element inclination `inc_xa` appears in the
canonical `w2` column. Consult `gradient_parameters` for column order.

For automatic xallarap selection, parameter batches and fused batch
likelihoods retain their existing standard router. A successful explicit
`warmup()` selects this router for the lifetime of that plan.
`clear_warmup()` restores automatic single-curve integration. Set
`Options(finite_source_backend="default")` to use the standard router for
both single-curve and batch calls. Explicit algebraic-boundary selection
does not support calibrated warmup or batch likelihoods.

The public package is always `lcbinint`; `lcbinint_jax` contains implementation
and research kernels and is not a second user-facing model API.

The returned `LightCurveInfo` has the same fields in value-only and gradient
modes. `magnifications` contains the best finite estimate; `status_names`
contains `ok`, `unconverged`, or `support_unproven`. `gradients` has one column
per name in `gradient_parameters`. A finite gradient candidate can be present when
`gradient_valid=False`. Check the flag before using the derivative. A valid
flag alone does not certify the numerical accuracy of every component.

For a triple lens, `q2` must remain positive. Concrete invalid values raise
the same validation error as the native path. A dynamically invalid `q2`
produces a finite fallback magnification with a non-success status when the
call is traced.

## Installation and precision

Install the JAX extra for differentiation, or the inference extra when using
NumPyro:

```bash
python -m pip install -e ".[jax]"
# or
python -m pip install -e ".[inference]"
```

Enable 64-bit JAX before constructing or compiling a light curve. The lens
polynomials, critical images, and caustic gradients are not supported in
32-bit mode.

```python
import jax
import jax.numpy as jnp
import lcbinint

jax.config.update("jax_enable_x64", True)
```

## Value and gradient

The parameter dictionary may contain JAX tracers. This example differentiates
a finite-source binary light curve with respect to the impact parameter:

```python
times = jnp.linspace(-0.5, 0.5, 200)
params = {
    "t0": 0.0,
    "tE": 1.0,
    "u0": 0.2,
    "alpha": 0.3,
    "s": 1.2,
    "q": 0.1,
    "rho": 0.01,
    "limb_darkening_c": 0.4,
}

curve = lcbinint.LightCurve(
    options=lcbinint.Options(
        coordinates="center_of_mass",
        tol=1.0e-4,
        reltol=1.0e-4,
    )
)

def loss(u0):
    active = dict(params)
    active["u0"] = u0
    return jnp.sum(curve(times, active).magnifications)

compiled_result = jax.jit(curve)(times, params)
compiled_magnification = compiled_result.magnifications
value, derivative = jax.jit(jax.value_and_grad(loss))(params["u0"])
gradient_result = curve(times, params, with_gradient=True)
u0_gradient = gradient_result.gradients[
    :, gradient_result.gradient_parameters.index("u0")
]
```

The first call includes JAX compilation. Reuse the compiled function with the
same time-array shape and model structure when measuring or fitting.

If automatic finite-source integration cannot meet the requested tolerance,
the result retains its best finite estimate and marks that epoch
`unconverged` or `support_unproven`. `curve.info(...)` is a compatibility
alias for the same result and exposes the detailed error estimates. Setting
either `tol` or `reltol` makes the other component's explicit zero meaningful,
so `tol=0, reltol=1e-5` is a purely relative request.

The backend selection also covers the native batch likelihood interface:

```python
rows = (params, {**params, "u0": 0.21})
result = curve.light_curve_log_likelihood_batch(
    times,
    observed_flux,
    flux_error,
    rows,
    distribution="gaussian",
    flux_mode="fit",
)
log_likelihood = result["log_likelihood"]
```

Gaussian and Student-t likelihoods and the native `fit` and `sample` flux
modes are supported. Gaussian `marginalize` is also supported. The returned
source and blend fluxes come from the same weighted two-column fit as the
native path, and JAX differentiates through that solve. The result dictionary
has the native keys and row-major shapes.

For a static binary lens with automatic resolution, the public JAX path uses
the native point-safety and caustic-band diagnostics. It routes epochs through
point source, guarded hexadecapole, Cartesian, polar, or converged
source-plane quadrature. Cartesian epochs use the native-calibrated 14
resolution buckets and an adjacent-bucket value check. These masks and bucket
choices are stopped-gradient; the selected magnification is differentiated.
Dynamic-separation trajectories retain the fused trajectory dispatcher because
the native caustic diagnostic cache describes one static lens geometry.

The pure-JAX binary image-root rule and the CPU FFI custom derivative rules
support first-order `jax.jvp`, `jax.grad`, and reverse mode. Nested
differentiation through those rules (for example `jax.hessian` or
`jax.grad(jax.grad(...))`) is intentionally rejected: the fixed-topology
implicit and native Jacobians have no second-order rule. This restriction
applies to finite-source dispatchers that select either backend; unrelated
ordinary-JAX trajectory algebra may still support higher derivatives.

## Differentiating several physical parameters

Positive parameters are usually easier to optimize in logarithmic
coordinates. A compact vector also makes the parameter scales explicit:

```python
reference = jnp.asarray([
    params["t0"],
    params["u0"],
    jnp.log(params["tE"]),
    params["alpha"],
    jnp.log(params["s"]),
    jnp.log(params["q"]),
    jnp.log(params["rho"]),
])

def unpack(theta):
    return {
        **params,
        "t0": theta[0],
        "u0": theta[1],
        "tE": jnp.exp(theta[2]),
        "alpha": theta[3],
        "s": jnp.exp(theta[4]),
        "q": jnp.exp(theta[5]),
        "rho": jnp.exp(theta[6]),
    }

def objective(theta):
    model = curve(times, unpack(theta))
    return jnp.sum(model)

value, gradient = jax.jit(jax.value_and_grad(objective))(reference)
```

For a triple lens, construct `LightCurve(lens="triple", ...)` and add `q2`,
`sep2`, and `ang` to the parameterization. The same `jit`, `grad`, `jvp`, and
`value_and_grad` interfaces apply.

The complete example renderer is
`tests/diagnostics/jax_ir/render_lens_gradient_figures.py`. It produces the
finite-source light curves and all parameter derivatives shown below:

![Binary finite-source light curve and derivatives](../assets/binary_lightcurve_gradients.png)

![Triple finite-source light curve and derivatives](../assets/triple_lightcurve_gradients.png)

The matching [binary](../assets/binary_caustics_trajectory.png) and
[triple](../assets/triple_caustics_trajectory.png) caustic/trajectory diagrams
use the same coordinate convention and physical parameters.

## Supported physical models

The differentiable public path supports:

- binary and triple lenses;
- point, uniform, linear, square-root, and two-coefficient finite sources;
- static single and binary sources;
- annual, terrestrial, and space-site parallax;
- circular and Kepler orbital motion for a binary lens;
- all single-source and binary-source xallarap modes;
- simultaneous composition of the supported higher-order effects.

Higher-order trajectories currently require VBM-compatible coordinates.
Triple-lens orbital motion is not part of the native physical model and is
therefore not exposed by the JAX backend.

For a static binary source, `binary_source_components()` returns
differentiable component trajectories and magnifications with the same field
layout as native. Binary-source xallarap remains differentiable through the
combined `LightCurve`; exposing its individual component diagnostic object is
the one unsupported component-helper combination.

## What is differentiated

The physical magnification is differentiated, but discrete numerical choices
are not. In particular:

- point-source and multipole image roots use implicit derivatives of the
  original lens equation;
- Cartesian and polar finite-source paths differentiate the continuous
  image-plane boundary and limb-darkening moments;
- source-plane quadrature differentiates its point-source evaluations;
- root discovery, image ordering, support masks, method selection, resolution
  buckets, and fallback decisions are stopped-gradient.

Stopping those discrete choices avoids differentiating iterative root-solver
history or a changing array topology. It does not freeze the motion of the
physical image boundary inside the selected support.

## Caustics and gradient checks

A finite source remains differentiable when its centre crosses a fold or
cusp: the integration includes the appearing or disappearing image area.
There is one physical exception. When the source limb is exactly tangent to a
caustic, the two one-sided derivatives generally differ, so no unique
gradient exists at that exact parameter value.

When checking a gradient with finite differences:

1. compare against a tighter independent calculation;
2. choose a step large enough to exceed the integration error;
3. check more than one step size;
4. avoid using an exact source-limb contact as the reference point.

An excessively small finite-difference step measures numerical quadrature
noise and stopped support changes rather than the physical derivative. Use
[Accuracy control](AccuracyControl.md) to set the primal error budget.

## NumPyro and HMC

The public callable can be used directly inside a NumPyro model:

```python
import numpyro
import numpyro.distributions as dist

observed_flux = jnp.ones(times.shape)
flux_error = 0.02

def model():
    standardized_u0 = numpyro.sample("standardized_u0", dist.Normal(0.0, 1.0))
    active = dict(params)
    active["u0"] = params["u0"] + 1.0e-3 * standardized_u0
    numpyro.sample(
        "flux",
        dist.Normal(curve(times, active), flux_error),
        obs=observed_flux,
    )
```

Standardize parameters or use an appropriate dense mass matrix. Near a fold,
posterior curvature normal to the caustic can be much larger than curvature
along it. For triple lenses, initialize the trajectory parameters before
releasing all lens-geometry parameters; an uninitialized fully coupled
ten-dimensional NUTS run can be poorly conditioned even when every gradient
is accurate.

The regression suite checks reverse-mode likelihood gradients, leapfrog
reversibility, and direct execution inside NumPyro NUTS. Longer diagnostic
runs are available in:

- `tests/diagnostics/jax_ir/benchmark_hmc.py`
- `tests/diagnostics/jax_ir/benchmark_hmc_multidim.py`

## Performance measurement

Separate compilation from steady-state execution and block until the result
is ready:

```python
compiled = jax.jit(jax.value_and_grad(objective))
compiled(reference)[0].block_until_ready()  # compile

value, gradient = compiled(reference)
value.block_until_ready()                    # timed steady-state call
```

The CPU backend uses fused C++ FFI kernels for the expensive root, discovery,
Cartesian, polar, multipole, source-plane, and trajectory operations. JAX
retains model composition and applies the chain rule to physical parameters.
For parallax fits, set `Options(t_lim=(start, stop), jax=True)` when the data
window is known. Only interpolation-safe Earth and spacecraft ephemeris rows
for that interval (plus the annual-parallax `t_ref` neighborhood) are embedded
as compiler constants.

## Troubleshooting

- A 32-bit error means `jax_enable_x64` was not set early enough.
- Recompilation usually means that an input shape or static model choice
  changed.
- A non-finite low-level result with `support_valid=False` is an explicit
  capacity or root-discovery failure, not a partial magnification.
- A noisy finite-difference comparison usually needs a tighter reference or a
  larger difference step.
- Higher-order effects in non-VBM coordinates deliberately raise
  `NotImplementedError`.

[Previous: Combining higher-order effects](CombinedEffects.md) ·
[Documentation home](readme.md) ·
[Next: Accuracy control](AccuracyControl.md)
