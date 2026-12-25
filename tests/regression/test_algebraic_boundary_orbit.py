"""Dynamic geometry, fused trajectory derivatives, and the vector separation ABI."""
import json
from pathlib import Path

import numpy as np
import pytest
import lcbinint as lc

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

CORE = ("t0", "u0", "tE", "alpha", "rho", "q", "s")


def parameters(orbit):
    p = dict(t0=0.2, u0=.12, tE=3., alpha=.4, rho=.003, q=.01, s=1.2,
             g1=.011, g2=-.005, g3=.009)
    if orbit == "kepler":
        p.update(lom_szs=.7, lom_ar=1.3)
    return p


def curve(orbit, coordinates="vbm", limb=0., tol=1e-6, **kwargs):
    return lc.LightCurve(orbital_motion=orbit, t_ref=.1,
        options=lc.Options(coordinates=coordinates, tol=tol, reltol=tol),
        limb_darkening=lc.LimbDarkening.linear(limb), **kwargs)


@pytest.mark.parametrize("orbit", ["circular", "kepler"])
@pytest.mark.parametrize("coordinates", ["vbm", "center_of_mass", "lcbinint"])
@pytest.mark.parametrize("limb", [0., .5])
def test_orbital_values_and_fused_derivatives_match_jax(orbit, coordinates, limb):
    model = curve(orbit, coordinates, limb)
    p = parameters(orbit)
    times = np.array([-1., -.3, .15, .4, 1.2])
    assert model.options.finite_source_backend == "algebraic_boundary"
    # Match the radial chart used by the JAX FFI for this parity check.
    if coordinates != "lcbinint":
        model.options.binary_integration_chart = "radial"
    ordinary = model(times, p)
    fused = model(times, p, with_gradient=True, with_diagnostics=True)
    assert fused.gradient_parameters == CORE + tuple(k for k in p if k not in CORE)
    np.testing.assert_allclose(fused.magnifications, ordinary.magnifications, rtol=2e-6, atol=2e-6)
    assert np.all(np.isfinite(fused.gradients))
    from lcbinint.jax_backend import magnification
    vector = jnp.array([p[k] for k in fused.gradient_parameters])
    def evaluate(v):
        return magnification(model._native, model.options, jnp.array(times),
            dict(zip(fused.gradient_parameters, v)), finite_source_backend="algebraic_boundary")
    actual = jax.jit(evaluate)(vector)
    np.testing.assert_allclose(actual, ordinary.magnifications, rtol=2e-8, atol=2e-8)
    reverse = jax.jit(jax.grad(lambda v: jnp.sum(evaluate(v))))(vector)
    np.testing.assert_allclose(reverse, np.sum(fused.gradients, axis=0), rtol=2e-7, atol=2e-7)
    for name in ("s", "q", "g1", "g2", "g3") + (("lom_szs", "lom_ar") if orbit == "kepler" else ()):
        step = 1e-4 * max(abs(p[name]), .01)
        plus = model(times, dict(p, **{name: p[name] + step})).magnifications
        minus = model(times, dict(p, **{name: p[name] - step})).magnifications
        fd = (plus-minus)/(2*step)
        np.testing.assert_allclose(fused.gradients[:, fused.gradient_parameters.index(name)], fd,
                                   rtol=2e-3, atol=2e-5)
    # Changing the supplied parameter values must not freeze the cached transform.
    changed = dict(p, g1=p["g1"]*1.2)
    second = model(times, changed, with_gradient=True)
    fresh = curve(orbit, coordinates, limb)
    fresh.options.binary_integration_chart = model.options.binary_integration_chart
    other = fresh(times, changed, with_gradient=True)
    np.testing.assert_allclose(second.gradients, other.gradients, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("orbit", ["circular", "kepler"])
@pytest.mark.parametrize("limb", [0., .5])
def test_orbit_integral_and_unsorted_batch_match_individual_geometry(orbit, limb):
    model = curve(orbit, limb=limb)
    p = dict(parameters(orbit), u0=.03, alpha=-.08, t0=0., tE=1.)
    times = np.array([.35, -.2, .1, .35, .6])
    result = model(times, p, with_diagnostics=True)
    geometry = model.finite_source_geometry(times, p)
    from lcbinint_jax import binary_algebraic_boundary_batch_ffi
    got = binary_algebraic_boundary_batch_ffi(jnp.array(geometry.source_x),
        jnp.array(geometry.source_y), jnp.array(geometry.separation),
        float(np.asarray(geometry.mass_ratio)[0]), p["rho"], limb_c=limb,
        absolute_tolerance=1e-6, relative_tolerance=1e-6)
    np.testing.assert_allclose(got, result.magnifications, rtol=1e-8, atol=1e-8)
    assert np.any(result.support_required)
    fused = model(times, p, with_gradient=True)
    assert np.all(np.isfinite(fused.gradients))
    np.testing.assert_allclose(fused.magnifications, result.magnifications, rtol=2e-6, atol=2e-6)
    individual = np.vstack([model(np.array([t]), p, with_gradient=True).gradients[0]
                            for t in times])
    np.testing.assert_allclose(fused.gradients, individual, rtol=2e-3, atol=2e-4)
    np.testing.assert_allclose(model(times, p, with_gradient=True,
        with_diagnostics=True).diagnostics["source_x"], geometry.source_x)


def test_vector_separation_shape_and_scalar_reverse_reduction():
    from lcbinint_jax import binary_algebraic_boundary_batch_ffi as call
    x, y = jnp.array([-.4, .2, .7]), jnp.array([.3, .2, .1])
    def evaluate(s):
        return call(x, y, s, .01, .001)
    scalar = evaluate(1.2)
    vector = evaluate(jnp.full_like(x, 1.2))
    np.testing.assert_array_equal(scalar, vector)
    gs = jax.grad(lambda s: jnp.sum(evaluate(s)))(1.2)
    gv = jax.grad(lambda s: jnp.sum(evaluate(s)))(jnp.full_like(x, 1.2))
    np.testing.assert_allclose(gs, jnp.sum(gv), rtol=1e-12)
    with pytest.raises(ValueError, match="separation"):
        evaluate(jnp.ones(2))


@pytest.mark.parametrize("coordinates", ["vbm", "center_of_mass", "lcbinint"])
@pytest.mark.parametrize("orbit,reference", [("kepler", 10063.7), ("circular", 0.), ("circular", 10063.7)])
def test_parallax_and_orbital_geometry_chain(coordinates, orbit, reference):
    p = dict(parameters(orbit), t0=10063.8, piEN=.018, piEE=.042)
    times = np.array([10062., 10063.5, 10064., 10065.])
    model = lc.LightCurve(orbital_motion=orbit, parallax=True, t_ref=reference,
        sky=lc.obs.SkyCoord(269.4084583, -28.6412583),
        options=lc.Options(coordinates=coordinates, tol=1e-6, reltol=1e-6))
    ordinary = model(times, p)
    fused = model(times, p, with_gradient=True)
    from lcbinint.jax_backend import magnification
    jax_values = magnification(model._native, model.options, jnp.array(times), p,
                              finite_source_backend="algebraic_boundary")
    np.testing.assert_allclose(jax_values, ordinary.magnifications, rtol=2e-8, atol=2e-8)
    for name in ("piEN", "piEE", "g1", "t0"):
        step = 1e-5
        plus = model(times, dict(p, **{name: p[name]+step})).magnifications
        minus = model(times, dict(p, **{name: p[name]-step})).magnifications
        np.testing.assert_allclose(fused.gradients[:, fused.gradient_parameters.index(name)],
                                   (plus-minus)/(2*step), rtol=2e-3, atol=2e-5)


@pytest.mark.parametrize("limb", [0., .5])
def test_kepler_values_against_independent_vbm(limb):
    vb = pytest.importorskip("VBMicrolensing").VBMicrolensing()
    vb.SetObjectCoordinates("17:57:38.03 -28:38:28.53")
    vb.Tol = vb.RelTol = 1e-7
    vb.a1 = limb
    p = dict(parameters("kepler"), u0=.03, alpha=-.08, t0=.1, tE=1.)
    times = np.linspace(-.2, .6, 13)
    vb.t0_par = .1
    vector = [np.log(p["s"]), np.log(p["q"]), p["u0"], p["alpha"],
              np.log(p["rho"]), np.log(p["tE"]), p["t0"], 0., 0.,
              p["g1"], p["g2"], p["g3"], p["lom_szs"], p["lom_ar"]]
    reference = np.asarray(vb.BinaryLightCurveKepler(vector, times.tolist())[0])
    if limb:
        # Direct VBM LD retains a strict-tolerance discrepancy at two epochs.
        # Use independently converged uniform-disc annuli, retaining all times.
        data = json.loads((Path(__file__).parents[1] /
            "data/algebraic_boundary/orbit_ld_reference.json").read_text())
        assert data["params"] == p
        np.testing.assert_array_equal(data["times"], times)
        reference = np.asarray(data["values"])
    result = curve("kepler", limb=limb, tol=1e-7)(times, p)
    np.testing.assert_allclose(result.magnifications, reference, rtol=3e-6, atol=3e-6)


@pytest.mark.parametrize("g2", [0., .01])
def test_face_on_circular_branch_has_finite_reverse_derivatives(g2):
    model = curve("circular")
    p = dict(parameters("circular"), g1=0., g2=g2, g3=0.)
    times = np.array([-.4, .1, .7])
    result = model(times, p, with_gradient=True)
    assert np.all(np.isfinite(result.gradients))
    from lcbinint.jax_backend import magnification
    def loss(g):
        return jnp.sum(magnification(model._native, model.options, jnp.array(times),
            dict(p, g1=g[0], g2=g[1], g3=g[2]), finite_source_backend="algebraic_boundary"))
    actual = jax.grad(loss)(jnp.array([0., g2, 0.]))
    assert np.all(np.isfinite(actual))
    np.testing.assert_allclose(actual, result.gradients[:, -3:].sum(axis=0), rtol=1e-8, atol=1e-8)


def test_native_orbital_derivative_mapping_requires_float64():
    with jax.experimental.disable_x64():
        with pytest.raises(RuntimeError, match="64-bit JAX"):
            curve("circular")(np.array([0.1]), parameters("circular"), with_gradient=True)


@pytest.mark.parametrize("coordinates", ["vbm", "center_of_mass", "lcbinint"])
def test_orbit_crosses_unit_separation_without_reusing_stale_geometry(coordinates):
    model = curve("circular", coordinates)
    p = dict(parameters("circular"), s=1., g1=.2, g2=.03, g3=.04)
    times = np.array([-.7, .1, .8, -.7])
    geometry = model.finite_source_geometry(times, p)
    assert np.min(geometry.separation) < 1. < np.max(geometry.separation)
    actual = model(times, p).magnifications
    independent = np.array([model(np.array([t]), p).magnifications[0] for t in times])
    np.testing.assert_allclose(actual, independent, rtol=2e-6, atol=2e-6)
    from lcbinint.jax_backend import magnification
    expected = magnification(model._native, model.options, jnp.array(times), p,
                             finite_source_backend="algebraic_boundary")
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize("orbit", ["circular", "kepler"])
def test_zero_reference_matches_native_t0_sentinel(orbit):
    p = parameters(orbit)
    times = np.array([-.4, .1, .7])
    model = lc.LightCurve(orbital_motion=orbit, t_ref=0.,
        options=lc.Options(coordinates="vbm", tol=1e-6, reltol=1e-6))
    native = model(times, p, with_gradient=True)
    from lcbinint.jax_backend import magnification
    actual = magnification(model._native, model.options, jnp.array(times), p,
                           finite_source_backend="algebraic_boundary")
    np.testing.assert_allclose(actual, native.magnifications, rtol=2e-8, atol=2e-8)
    step=1e-5
    fd=(model(times, dict(p,t0=p["t0"]+step)).magnifications-
        model(times, dict(p,t0=p["t0"]-step)).magnifications)/(2*step)
    np.testing.assert_allclose(native.gradients[:,0],fd,rtol=2e-3,atol=2e-5)


@pytest.mark.parametrize("orbit", ["static", "face_on", "circular", "kepler"])
def test_binary_angular_route_depends_on_projected_orbit(orbit):
    model = curve("circular" if orbit == "face_on" else orbit, limb=.5, tol=1e-3)
    p = dict(t0=0., u0=.03, tE=1., alpha=-.08, rho=.003, q=.001, s=1.)
    if orbit != "static":
        p.update(g1=.2, g2=.03, g3=.04)
    if orbit == "face_on":
        p.update(g1=0., g3=0.)
    if orbit == "kepler":
        p.update(lom_szs=.7, lom_ar=1.3)
    times = np.linspace(-.35, .65, 101)
    if orbit == "face_on":
        np.testing.assert_array_equal(model.finite_source_geometry(times, p).separation,
                                      np.full(times.shape, p["s"]))
    for gradient in (False, True):
        result = model(times, p, with_gradient=gradient, with_diagnostics=True)
        methods = set(result.diagnostics["finite_source_method_name"])
        assert "quadrupole" in methods
        assert "algebraic_boundary" in methods
        # Large separation steps have a second clearance route in the
        # derivative audit. The value-only route keeps its original policy.
        assert ("hexadecapole" in methods) == (gradient or orbit in ("static", "face_on"))
        if gradient and orbit in ("circular", "kepler"):
            reference = curve(orbit, limb=.5, tol=1e-7)(
                times, p, with_gradient=True, with_diagnostics=True)
            use = np.asarray(result.diagnostics["finite_source_method_name"]) == "hexadecapole"
            assert result.gradient_valid[use].all()
            np.testing.assert_allclose(result.magnifications[use], reference.magnifications[use],
                                       rtol=1.e-5)
            np.testing.assert_allclose(result.gradients[use], reference.gradients[use],
                                       rtol=1.e-3, atol=1.e-3)
        assert np.all(result.value_converged)


@pytest.mark.parametrize("orbit", ["circular", "kepler"])
def test_projected_orbit_gradient_after_full_revolutions(orbit):
    model = curve(orbit, coordinates="lcbinint")
    p = parameters(orbit)
    # Exercise arbitrary extra-column order and both signs of the elapsed time.
    last = p.pop("g1")
    p["g1"] = last
    times = np.array([900., -930., .1, 900.])
    local = np.random.default_rng(102).normal(size=(len(times), 5))
    def weighted_geometry(params):
        geo = model.finite_source_geometry(times, params)
        return (local[:, 0]*geo.source_x + local[:, 1]*geo.source_y
                + local[:, 2]*params["rho"] + local[:, 3]*geo.mass_ratio
                + local[:, 4]*geo.separation)
    names, gradients, valid = model._map_algebraic_trajectory_gradients(
        times, p, dict(local_gradients=local, gradient_valid=np.ones(len(times), dtype=bool)))
    assert valid.all()
    assert names == CORE + tuple(k for k in p if k not in CORE)
    for j, name in enumerate(names):
        step = 2e-8 * max(1., abs(p[name]))
        plus = weighted_geometry({**p, name: p[name] + step})
        minus = weighted_geometry({**p, name: p[name] - step})
        np.testing.assert_allclose(gradients[:, j], (plus-minus)/(2*step),
                                   atol=3e-5, rtol=2e-6, err_msg=name)


@pytest.mark.parametrize("orbit", ["circular", "kepler"])
def test_sparse_orbital_errors_match_full_trajectory_jacobian(orbit):
    model = curve(orbit)
    p = parameters(orbit)
    del p["g1"]  # Check only the returned columns, in caller order.
    p["g2"] = p.pop("g2")
    times = np.array([.4, -.3, .4, .1, 1.2])
    local = np.random.default_rng(617).normal(size=(times.size, 5))
    rows = np.array([3, 0, 2])
    errors = np.ones((3, 5)) * np.array([1e-12, 1e-2, 1e-12])[:, None]
    def diagnostic():
        return dict(local_gradients=local, gradient_valid=np.zeros(times.size, bool),
                    gradient_stop=["unchecked"] * times.size,
                    angular_gradient_budget=dict(rows=rows, errors=errors, atol=1e-6, rtol=1e-6))
    native, reference = diagnostic(), diagnostic()
    names, gradients, valid = model._map_algebraic_trajectory_gradients(times, p, native)
    assert not hasattr(model, "_algebraic_trajectory_jacobian")
    # An extra inactive geometry coordinate requests the general Jacobian.
    full_names, full, full_valid = model._map_algebraic_trajectory_gradients(
        times, dict(p, piEN=0.), reference)
    assert names == full_names[:-1]
    np.testing.assert_allclose(gradients, full[:, :-1], rtol=1e-10, atol=1e-11)
    np.testing.assert_array_equal(valid, [False, False, True, True, False])
    np.testing.assert_array_equal(valid, full_valid)
    assert native["gradient_stop"] == reference["gradient_stop"]

    # Compare the absolute error of every fitted column, even when two
    # different error estimates would lead to the same validity flag.
    ordered = CORE + ("g1", "g2", "g3") + (("lom_szs", "lom_ar") if orbit == "kepler" else ())
    packed = np.array([p.get(k, 0.) for k in ordered])
    _, bounds = model._native._orbital_gradient_rows(times, packed, local, native["angular_gradient_budget"])
    _, transform = model._algebraic_trajectory_jacobian
    jacobian = np.asarray(transform(np.array([p.get(k, 0.) for k in full_names]), times))
    local_error = errors + 16*np.finfo(float).eps*np.abs(local[rows])
    expected = np.einsum("ni,nip->np", local_error, np.abs(jacobian[rows, :, :-1]))
    np.testing.assert_allclose(bounds[:, [ordered.index(k) for k in names]], expected,
                               rtol=1e-10, atol=1e-16)


@pytest.mark.parametrize("orbit", ["circular", "kepler"])
def test_dense_moving_caustic_uses_certified_clearance(orbit):
    p = dict(t0=0., u0=.03, tE=1., alpha=-.08, rho=.003, q=.001,
             s=1., g1=.2, g2=.03, g3=.04)
    if orbit == "kepler":
        p.update(lom_szs=.7, lom_ar=1.3)
    times = np.linspace(-.35, .65, 601)

    def evaluate(tol):
        return curve(orbit, limb=.5, tol=tol)(
            times, p, with_gradient=True, with_diagnostics=True)

    fast, reference = evaluate(1.e-3), evaluate(1.e-7)
    methods = np.asarray(fast.diagnostics["finite_source_method_name"])
    direct = np.asarray(reference.diagnostics["finite_source_method_name"]) == "algebraic_boundary"
    check = (methods == "hexadecapole") & direct
    assert np.any(check) and np.any(methods == "algebraic_boundary")
    assert np.all(fast.value_converged & reference.value_converged)
    for result in (fast, reference):
        assert np.all(result.support_certified[result.support_required])
    np.testing.assert_allclose(fast.magnifications, reference.magnifications, rtol=1.e-5)
    assert np.all(fast.gradient_valid[check])
    np.testing.assert_allclose(fast.gradients[check], reference.gradients[check],
                               rtol=1.e-3, atol=1.e-3)


def test_moving_planet_checks_omitted_terms_without_requesting_derivatives():
    # Outside the caustic an accepted topology test can still leave a
    # measurable sixth-order flux error, or a poor derivative in rho.
    p = dict(t0=0., u0=.01, tE=1., alpha=-.08, rho=.001, q=.0001,
             s=.95, g1=.03, g2=.03, g3=.04, lom_szs=.7, lom_ar=1.3)
    times = np.linspace(-.35, .65, 1001)
    model = curve("kepler", limb=.5, tol=1.e-3)
    ordinary = model(times, p)
    fused = model(times, p, with_gradient=True, with_diagnostics=True)
    reference = curve("kepler", limb=.5, tol=1.e-7)(times, p, with_gradient=True)
    for values in (ordinary.magnifications, fused.magnifications):
        np.testing.assert_allclose(values, reference.magnifications, rtol=1.e-5)
    j = fused.gradient_parameters.index("rho")
    valid = fused.gradient_valid
    assert np.count_nonzero(valid) > .99 * len(times)
    np.testing.assert_allclose(fused.gradients[valid, j], reference.gradients[valid, j],
                               atol=1.e-3, rtol=1.e-3)


@pytest.mark.parametrize("orbit", ["circular", "kepler"])
def test_moving_limb_derivative_retry(orbit):
    # The flux already met tolerance. The original limb rule left errors
    # around 0.015 in the local y and radius partials at this epoch.
    p = dict(t0=0., u0=.01, tE=1., alpha=-.08, rho=.001, q=.0001,
             s=.95, g1=.03, g2=.03, g3=.04)
    if orbit == "kepler":
        p.update(lom_szs=.7, lom_ar=1.3)
    t = np.linspace(-.35, .65, 1001)[463:464]
    result = curve(orbit, limb=.5, tol=1.e-3)(
        t, p, with_gradient=True, with_diagnostics=True)
    assert result.value_converged[0] and result.gradient_valid[0]
    assert result.support_required[0] and result.support_certified[0]
    reference = curve(orbit, limb=.5, tol=1.e-7)
    for i, name in enumerate(result.gradient_parameters):
        h = 1.e-8 if name in ("rho", "q") else 1.e-6
        for step in (h, h/2):
            plus = reference(t, {**p, name: p[name]+step}).magnifications
            minus = reference(t, {**p, name: p[name]-step}).magnifications
            np.testing.assert_allclose(result.gradients[:, i], (plus-minus)/(2*step),
                                       atol=1.e-4, rtol=1.e-4, err_msg=name)
