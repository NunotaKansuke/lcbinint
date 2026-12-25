# Binary integration experiments

## Angular slicing

Native single-source binary models in VBM or center-of-mass coordinates can select their deep integration chart per curve.

```python
options = lcbinint.Options(coordinates="vbm", binary_integration_chart="angular",
                           finite_source_tol=1e-4, finite_source_reltol=1e-4)
curve = lcbinint.LightCurve(lens="binary", ld_c=0.5, options=options)
values = curve(times, params)
derivatives = curve(times, params, with_gradient=True, with_diagnostics=True)
```

The same setting controls scalar and value-plus-gradient calls. An explicit `"radial"` selects the standard radial solver. Point-source and multipole decisions use the ordinary finite-source tolerances. The angular chart handles uniform sources and linear limb darkening with coefficients from zero to one.

On each image-plane ray the solver finds all radial intervals that map into the source disk. Projected fold counts determine the angular sectors. The uniform flux is a sum of half differences of squared radii. For linear limb darkening, the square-root intensity is integrated across each interval after removing its endpoint zeros. Brightness and its geometry derivatives share the radial roots. Local quadrature differences, propagated inner error and roundoff contribute to the absolute flux error estimate. The solver can refine the same sectors to meet the requested absolute or relative budget.

For an image that closes at both ends of an angular sector, the flux and its five local geometry derivatives use the same nested quadrature nodes for uniform and linear limb darkening. Both moving radial endpoints are polished together. The derivative reuses the lens map and slope at each converged endpoint. The radius derivative is tested after flux normalization. Across nearby epochs the solver checks the continued folds by counting positive radial roots between them. Each observed jump consumes at least one zero of the projective discriminant, with multiplicity. A matching global upper bound accounts for all folds around the circle.

When an explicitly angular finite disk passes the point-source checks, the solver can retain its leading finite-size correction, proportional to the brightness-weighted second moment and the Laplacian of the point magnification. The diagnostic method is `quadrupole`. Values and gradients use the same physical center images, and the corrected flux must satisfy the same tolerance with the propagated error estimate. A zero-radius source uses `point_source`.

At a grazing caustic a root may cease to be simple. Uniform and linear unnormalized flux increase with source radius, so two nearby concentric source disks can enclose the central flux. The diagnostic stop records `concentric_flux_enclosure` when this check supplies the value. The reported error includes the numerical integration estimates for the two disks. A grazing derivative can jump or diverge. If the central derivative is unresolved, a derivative at the inner radius may be returned with `gradient_valid=False`; the gradient stop identifies it. A finite row alone does not establish differentiability.

For deep angular integrations, `value_converged` requires complete angular support and an estimated error within the public flux budget. A disk crossing a fold can have a smooth derivative if its rim intersects the fold transversely. The native gradient check first seeks clearance for the disk or a positive gap from both critical-curve offsets by the source radius. The latter excludes a tangency even when the disk contains a caustic. Within the ordinary guard band the solver requires a resolved gap and a second integration from the other lens. The discrepancy enters the gradient error estimate.

The native solver can refine witnessed sectors when a derivative misses its budget. It propagates local errors through the trajectory Jacobian before testing all requested parameter components. This includes supported source motion, lens motion and parallax. Check `gradient_valid` even if all values converge. Request `with_diagnostics=True` to inspect `gradient_stop`.

| Stop | Meaning |
| --- | --- |
| `angular_gradient_within_budget` | The geometric and propagated numerical checks passed. |
| `angular_gradient_accuracy_limited` | At least one propagated component missed the numerical budget. |
| `angular_caustic_gradient_unverified` | The solver could not establish enough clearance or verify a near-contact result. |
| `inner_radius_gradient_at_unresolved_limb_contact` | The returned candidate belongs to a smaller disk. |

These estimates do not prove differentiability. The support flag concerns the image integral and does not establish derivative accuracy.

The clearance check encloses the critical curve over intervals of its phase. Inside each proved image disk, it maps the linear phase displacement with its direction and bounds the nonlinear remainder. This can give a much smaller source-plane enclosure near a cusp. A previously proved lower distance bound for an interval can be reused at a nearby source after subtracting its displacement and a roundoff allowance.

With no explicit chart option, the development switches `LCBININT_TEST_RAY_VALUE=1` and `LCBININT_TEST_RAY_ONLY=1` select angular integration for scalar and gradient calls respectively. `exact` in place of `1` requests exact projection. `LCBININT_TEST_RAY_TOL` overrides the internal angular accuracy for experiments and also enables angular gradients. An explicit per-curve chart uses the public tolerances. Run `python check_ray.py --package /path/to/build` to check routing, limb darkening, finite differences and grazing contacts.

To audit angular coverage independently, build the contact reporter from the
checkout root and run the exact-rational comparison (requires SymPy and GSL):

```sh
mkdir -p build-angular-check
c++ -std=c++17 -O2 -Isrc -Ithird_party/skowron_gould $(gsl-config --cflags) \
    experiments/binary-boundary-gradient/check_projection_contacts.cpp \
    third_party/skowron_gould/SkowronGould.cpp $(gsl-config --libs) -lquadmath \
    -Wl,-rpath,"$(gsl-config --prefix)/lib" -o build-angular-check/contacts
python experiments/binary-boundary-gradient/check_projection_contacts.py build-angular-check/contacts
```

The check perturbs the position and radius around cases 360 and 3267, and
includes case 429 with ten physical contacts at its central epoch. For
case 7021 it checks both polar origins at three epochs. Four nearby contacts
in the heavy-lens chart enclose a sector with four radial crossings. Each
standalone solve gets no image witnesses. The oracle compares the physical
contact list, requires a resolved motion for each contact, and checks the
number of positive intersections at the midpoint of every angular sector.

## Source-rim moments

`LCBININT_TEST_RIM_ORDER=64` selects a separate fixed-order experiment that combines the usual scalar integral with a shape derivative on the source limb. It can converge rapidly on a smooth limb and give poor gradients when the limb crosses a caustic. Run one experiment switch at a time.

## Direct fused probe

`LCBININT_TEST_DIRECT_FUSED=1` disables the value-mesh plus tangent-replay split and carries value and tangent quantities through the same adaptive mesh. This is a diagnostic speed probe only: it is substantially cheaper on smooth cases, but the first-pass mesh is not a sufficient topology/gradient certificate for every configuration. Difficult regression cases 360 and 2176 show large gradient errors, so this switch is not enabled by the production route and its results are always reported as uncertified.

## Pole-guided radial nodes

Apply `pole-mesh.patch` to an isolated source copy of this branch with `git apply`, then build the Python module normally. The branch supplies `discriminant_radial_nodes.hpp` and `radial_quadrature_poles.hpp`. With `LCBININT_TEST_POLE_MESH=1` in a fresh process, binary uniform finite-source gradient calls reuse the scalar controller. Value calls and other brightness profiles keep their original routes.

Run `python check_pole_mesh.py --package /path/to/build` with the Python interpreter used to build the module. The script checks all seven public gradients via central differences at two steps. It includes the difficult original epoch and a nearby radius that requires passing quadrature hints to repaired subspans.

The experimental controller computes complex discriminant roots at runtime and distributes nodes using their inverse distances plus a uniform background. The 31-point Kronrod rule shares 15 Gauss values for a local flux error estimate. If further refinement is needed it switches to nested Fejér nodes. When the support solver inserts missing physical boundaries, each new subspan can inherit the parent roots lying inside it. The scalar acceptance criterion does not establish gradient convergence. Returned gradients are marked experimental. The material derivative uses the motion of the physical span boundaries, treating the pole-guided sampling density as a quadrature choice.
