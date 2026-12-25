[Documentation home](readme.md) · [Next: Light curve functions](LightCurves.md)

# Binary lenses

> VBMicrolensing correspondence: [BinaryLenses.md](https://github.com/valboz/VBMicrolensing/blob/main/docs/python/BinaryLenses.md). Parameter values are kept the same; only the Python API calls are translated to `lcbinint`.

## Binary lensing with point sources

```python
import lcbinint

s = 0.8
q = 0.1
y1 = 0.015
y2 = 0.0

image_plane = lcbinint.image.ImagePlane(
    q=q, s=s, x=y1, y=y2, coordinates="lcbinint"
)
images = image_plane.image_table()
magnification = images["magnification"].sum()
print("Magnification of a point source =", magnification)
```

## Binary lensing with extended sources

```python
rho = 0.01

magnification = lcbinint.binary_ray_shooting(
    y1,
    y2,
    s=s,
    q=q,
    rho=rho,
    options=lcbinint.Options(tol=1e-3),
)
print("Binary-lens magnification =", magnification)
```

The direct calculation is useful for fitting, while separate source- and
image-plane panels show what produced that number. Caustics are curves in the
source plane; critical curves and finite images belong to the image plane.

```python
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

image_plane = lcbinint.image.ImagePlane(
    q=q, s=s, x=y1, y=y2, rho=rho, coordinates="lcbinint"
)
caustics = image_plane.caustics()
critical_curves = image_plane.critical_curves()
image_regions = image_plane.ray_shooting_images(resolution=300)

fig, (source_ax, image_ax) = plt.subplots(1, 2, figsize=(6.6, 3.1))

for x, y in zip(caustics.x, caustics.y):
    source_ax.plot(x, y, color="tab:red", lw=1.1)
source_ax.add_patch(Circle(
    (y1, y2), rho, fill=False, edgecolor="tab:blue", linewidth=1.4
))
source_ax.set(title="Source plane", xlabel="x", ylabel="y", aspect="equal")

for x, y in zip(critical_curves.x, critical_curves.y):
    image_ax.plot(x, y, color="black")
for region in image_regions:
    if len(region.points):
        image_ax.scatter(region.points[:, 0], region.points[:, 1], s=2, color="tab:red")
image_ax.set(title="Image plane", xlabel="x", ylabel="y", aspect="equal")

fig.tight_layout()
plt.show()
```

![Binary-lens image plane](figures/BinaryLens_images.png)

## Astrometric microlensing

Use a single source and a binary or triple lens. The source can be a point
(`rho=0`) or a circular disk with uniform brightness or linear limb darkening.

```python
import numpy as np
import lcbinint as lc

times = np.linspace(-1., 1., 129)
params = dict(t0=0., tE=1., u0=.045, alpha=.56, q=.1, s=1.1, rho=.01)
curve = lc.LightCurve(lens="binary", options=lc.Options(coordinates="vbm"),
                      limb_darkening=lc.LimbDarkening.linear(.45))
r = curve.astrometry(times, params, with_gradient=True, tol=1e-4)
mu = r.magnifications
shift = r.shift[r.value_converged]
i = r.gradient_parameters.index("rho")
d_shift_d_rho = r.shift_gradients[r.gradient_valid, :, i]

triple = lc.LightCurve(lens="triple", options=lc.Options(coordinates="vbm"))
r3 = triple.astrometry(times, params, q2=.02, sep2=.67, ang=1.3)
```

`curve(times, params, with_astrometry=True)` is shorthand for
`curve.astrometry(times, params)`. Both return an `AstrometryResult`.
Photometry-only calls skip the first moments entirely.

* `source`, `centroid`, and `shift` have shape `(epochs, 2)` in the model's
  lens-frame (x, y) axes. The centroid weights every unresolved image by
  its unsigned flux. The shift equals `centroid - source`. Multiply by the
  angular Einstein radius to convert to angular units. Lens light, unrelated
  blends and rotation to celestial east and north are outside this model.
* Use the same `vbm`, `vbm_center_of_mass`, or `center_of_mass` convention as
  for the light curve. In `vbm`, the source follows the lcbinint trajectory.
  Comparing with VBMicrolensing's native image axes requires the corresponding
  sign and origin transforms for both source and centroid. For a moving
  binary the axes follow the instantaneous lens frame.
* `with_gradient=True` adds `gradients` for magnification and
  `centroid_gradients` and `shift_gradients` for the two positions. Each
  appends an axis in `gradient_parameters` order. The limb law is held fixed.
  Static NumPy calls need no JAX installation. Higher-order trajectories
  reuse the JAX x64 trajectory model and its restrictions.
* `method` is 0 for a point source, 1 for smooth disk quadrature and 2 for
  angular integration. A numerical failure returns -1 and NaNs for that
  epoch. Check `value_converged` and `gradient_valid` separately. A finite
  candidate may fail a convergence or contact check.
* The default tolerance uses the smallest positive integration tolerance
  configured on the curve, with a fallback of `1e-4`. An explicit `tol`
  controls the mixed error target `tol * (1 + abs(component))` on local
  values and requested partials. `magnification_error` and `centroid_error`
  are quadrature estimates. They do not bound root roundoff or provide
  precision certification. Use `exact=True` to skip smooth approximations
  and check convergence by tightening `tol`. Angular integration is numerical.

For JAX x64, construct the curve with `Options(jax=True)`. The CPU build
uses JAX FFI when available and falls back to a Python callback otherwise.
Both supply analytic first derivatives to `jax.jacfwd` and `jax.jacrev`.
Keep the limb coefficients and integration settings static. NumPy calls
with higher-order motion also compile the trajectory with JAX. Reuse the
same curve, epoch count and parameter names to amortize compilation.
A rejected local tangent yields NaNs under automatic differentiation.
Second derivatives are unsupported.

```python
import jax
jax.config.update("jax_enable_x64", True)
jc = lc.LightCurve(options=lc.Options(jax=True, coordinates="vbm"))
def shifts(q):
    return jc.astrometry(times, params, q=q).shift
d_shift_d_q = jax.jit(jax.jacrev(shifts))(params["q"])
```

### Binary image covariance

For a single source and a binary lens, set `moment_order=2` to include the
flux-normalized central second moments of all unresolved images. The default
`moment_order=1` skips these terms and leaves the covariance fields as `None`.

```python
r = curve.astrometry(times, params, moment_order=2, with_gradient=True)
Q = r.covariance                              # (epochs, 2, 2)
Qxy = Q[:, 0, 1]
i = r.gradient_parameters.index("rho")
dQ_drho = r.covariance_gradients[..., i]      # (epochs, 2, 2)
theta_E_mas = 2.0                            # example Einstein radius in mas
Q_mas2 = Q * theta_E_mas**2
```

For total lensed flux $F$ and image centroid $C$, the tensor is

$$
Q_{ij}=\frac{1}{F}\int I(\boldsymbol{x})
    (x_i-C_i)(x_j-C_j)\,d^2x.
$$

It measures the spread of the image light in units of $\theta_E^2$.
Even a point source can have nonzero covariance from the separation of
its images. A finite source also contributes the extent of each image.
The two off-diagonal entries are identical. Translation and simultaneous
reversal of both lens axes leave $Q$ unchanged. For a rotation $R$ from
the instantaneous lens frame to sky axes, use $R Q R^\mathsf{T}$ at each
epoch. Apply the corresponding product rule if $R$ depends on the fitted
parameters.

* `covariance_error` has the same shape and units as `covariance`.
  Check `value_converged` before using any requested values.
* With `with_gradient=True`, `covariance_gradients` and
  `covariance_gradient_error` have shape `(epochs, 2, 2, n_params)`.
  The final axis follows `gradient_parameters`. Check `gradient_valid`.
  The estimates propagate integration errors through normalization and
  centring and use absolute Jacobian weights for the parameter transform.
  Point sources have zero quadrature error. Root and floating-point errors
  can still be present. The tolerance applies to the local partials.
* JAX x64 can differentiate `covariance` directly. Keep `moment_order` static
  and use the default `with_gradient=False` inside the differentiated function.

```python
def covariance(q):
    return jc.astrometry(times, params, q=q, moment_order=2).covariance

dQ_dq = jax.jit(jax.jacfwd(covariance))(params["q"])
```

### How the moments are evaluated

On a binary ray with direction $e^{i\theta}$ and occupied interval $[a,b]$,
the uniform flux integrand is $(b^2-a^2)/2$ and the complex first moment is
$e^{i\theta}(b^3-a^3)/3$. For a binary second moment the same roots give
$(b^4-a^4)\,\boldsymbol{e}\boldsymbol{e}^\mathsf{T}/4$ with
$\boldsymbol{e}=(\cos\theta,\sin\theta)$. The solver differentiates the
two radii, the direction, and the integration weights. It subtracts
$C C^\mathsf{T}$ after dividing the raw second moment by the flux.

On a triple-lens ring of
radius $R$ an occupied arc of width $w$ and midpoint $m$ contributes
$Rw$ and $2R^2\sin(w/2)e^{im}$ per unit radius. The linear limb term
shares the quadrature samples. Moving boundaries and the final quotient are
differentiated before transforming back to the trajectory frame.

Away from caustics, the solver continues centre images to disk nodes.
With five source radii of clearance it usually starts with a centre and
hexagon. For binary and triple partials on AVX-512, larger disks can start
with two pairs of concentric squares. This evaluates a degree-seven rule
and a degree-five check on the same 17 source positions.

With only 1.6 radii of clearance the solver requires agreement between
higher-order disk rules. For partials the first Gauss–Radau rule uses
eight inner and sixteen outer directions. The relative rotation cancels
the eighth angular harmonic. If needed, a second Gauss–Radau rule adds
rings with 16, 16 and 24 directions from the inside out. Value-only
requests use 24 directions on each final ring. A large discrepancy between
the hexagon and the next rule triggers a further check even when two
higher-order estimates agree. If the clearance, image or error checks
fail, the solver integrates the occupied angular regions directly.

For an isolated binary image bounded by two folds, the solver refines
a shared set of rays for the uniform and limb terms. It uses distinct
weights for their different behaviour at the folds. For derivatives the
nested angular grids use 2, 5, 11, 23 and 47 interior rays before falling
back to adaptive integration. The first two estimates must agree before
the solver can stop at five rays. A triple-lens limb arc can reuse three
of its first seven directions for an embedded estimate. Near a tangency,
the solver can refine the arc endpoint and its motion in higher precision.

Within a finite-source batch, centre images can predict the next set.
For a moving binary at fixed mass ratio, the solver first checks that one
continuous caustic enclosure covers both separations. For triples, the
masses and lens positions must stay fixed and a separate image count must
agree. In both cases the source step must fit inside a region certified
free of caustics. Failure of the convergence, parity or separation checks
triggers a fresh solve. The seeds are local to the call. Roundoff and the
adaptive integration path can vary with epoch order.

If a binary angular derivative fails numerically, the solver can retry
the values alone within the same integration budget. These epochs can have
`value_converged=True` and `gradient_valid=False`. In particular, a very small
source near a fold or cusp can have usable covariance and unresolved tangents.

On supported x86-64 CPUs, GCC builds can evaluate disk nodes, binary
radial moments and narrow triple-lens limb arcs with AVX-512 within one
thread. Runtime dispatch keeps a scalar path for other CPUs. Define
`LCBININT_ASTROMETRY_SCALAR`
when compiling to disable this astrometric vectorization for comparison.

[Documentation home](readme.md) · [Next: Light curve functions](LightCurves.md)
