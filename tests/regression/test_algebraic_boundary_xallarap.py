"""Source motion composed with lens motion and observer displacement."""
import numpy as np
import pytest

import lcbinint as lc

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

MODES = [
    ("circular_elements", dict(period_xa=12., inc_xa=.6)),
    ("orbital_elements", dict(period_xa=12., inc_xa=.6, ecc_xa=.3, peri_xa=.8)),
    ("circular_velocity", dict(w1=.02, w2=1.1, w3=.3)),
    ("kepler_velocity", dict(w1=.02, w2=1.1, w3=.3, xa_szs=.2, xa_ar=1.5)),
]
TIMES = 7500. + np.array([-6.3, -3.2, -1.2, .5, 2.6, 4.7, 6.8])


def configuration(mode, extra, orbit):
    p = dict(s=.9, q=.1, t0=7500., u0=.2, tE=30., alpha=.7, xi_1=.006,
             xi_2=-.003, rho=.004, **extra)
    kw = dict(orbital_motion=orbit, xallarap=mode, t_ref=7500., ld_c=.5)
    if orbit != "static":
        table = np.array([[2457480., 11., -8., .01], [2457500., 12., -7., .012],
                          [2457520., 13., -6., .014]])
        kw.update(site=lc.obs.Site("space", table), parallax=True,
                  sky=lc.obs.SkyCoord(270., -30.))
        p.update(piEN=.03, piEE=-.02, g1=.011, g2=-.005, g3=.005)
    if orbit == "kepler":
        p.update(lom_szs=.7, lom_ar=1.3)
    return p, kw


def curve(kw, tol=1.e-4, **options):
    return lc.LightCurve(**kw, options=lc.Options(
        coordinates="vbm", tol=tol, reltol=tol, **options))


@pytest.mark.parametrize("mode,extra", MODES)
@pytest.mark.parametrize("orbit", ["static", "circular", "kepler"])
def test_xallarap_partial_derivatives(mode, extra, orbit):
    p, kw = configuration(mode, extra, orbit)
    model = curve(kw)
    assert model.options.finite_source_backend == "algebraic_boundary"
    result = model(TIMES, p, with_gradient=True, with_diagnostics=True)
    compact = model(TIMES, p, with_gradient=True)
    assert result.value_converged.all() and result.gradient_valid.all()
    assert result.support_certified[result.support_required].all()
    assert compact.gradient_parameters == result.gradient_parameters
    assert len(result.gradient_parameters) == len(p)
    np.testing.assert_array_equal(compact.gradient_valid, result.gradient_valid)
    np.testing.assert_allclose(compact.gradients, result.gradients, rtol=1e-10, atol=1e-9)

    strict = curve(kw, 1.e-7)
    for i, key in enumerate(result.gradient_parameters):
        if key == "w2" and "inc_xa" in p:
            key = "inc_xa"
        h = 1.e-5 if key == "t0" else 1.e-6 * max(1., abs(p[key]))
        for step in (h, h/2):
            plus, minus = [strict(TIMES, {**p, key: p[key]+sign*step}) for sign in (1, -1)]
            assert plus.value_converged.all() and minus.value_converged.all()
            reference = (plus.magnifications - minus.magnifications)/(2*step)
            error = abs(result.gradients[:, i] - reference) / np.maximum(1., abs(reference))
            assert np.max(error) < 1.e-4, (key, error)


@pytest.mark.parametrize("mode,extra", [MODES[0], MODES[-1]])
def test_traced_xallarap_pullback(mode, extra):
    p, kw = configuration(mode, extra, "kepler")
    model = curve(kw)
    result = model(TIMES, p, with_gradient=True)
    names = tuple(p)

    def evaluate(vector):
        return model(jnp.asarray(TIMES), dict(zip(names, vector))).magnifications

    vector = jnp.asarray(list(p.values()))
    values, pullback = jax.vjp(jax.jit(evaluate), vector)
    weights = jnp.linspace(-.5, .8, len(TIMES))
    (reverse,) = pullback(weights)
    columns = [result.gradient_parameters.index("w2" if k == "inc_xa" else k) for k in names]
    np.testing.assert_allclose(values, result.magnifications, rtol=1e-6)
    np.testing.assert_allclose(reverse, weights @ result.gradients[:, columns],
                               rtol=1e-5, atol=1e-5)


def test_implicit_xallarap_keeps_existing_batch_backend():
    p, kw = configuration(*MODES[0], "static")
    model = curve(kw)
    legacy = curve(kw, finite_source_backend="default")
    assert model.supports_fused_light_curve_likelihood
    rows = [p, dict(p, u0=.22)]
    np.testing.assert_array_equal(model.magnification_batch(TIMES, rows),
                                  legacy.magnification_batch(TIMES, rows))
    flux = np.arange(len(TIMES), dtype=float)
    args = TIMES, flux, np.ones_like(flux), rows
    actual = model.light_curve_log_likelihood_batch(*args)
    expected = legacy.light_curve_log_likelihood_batch(*args)
    assert actual.keys() == expected.keys()
    for key in expected:
        np.testing.assert_array_equal(actual[key], expected[key])


def test_failed_value_status_disqualifies_finite_candidate():
    # Check status propagation independently of the solver's routing decisions.
    p, kw = configuration(*MODES[0], "static")
    model = curve(kw, finite_source_backend="default")
    status = np.array([lc.LightCurveInfo.OK, lc.LightCurveInfo.UNCONVERGED])
    _, gradients, valid = model._evaluate_gradients(TIMES[:2], p, eligible=status)
    assert np.isfinite(gradients).all()
    assert np.any(gradients[1] != 0.)
    np.testing.assert_array_equal(valid, [True, False])


def test_automatic_xallarap_warmup_uses_standard_router_until_cleared():
    p, kw = configuration(*MODES[0], "static")
    model = curve(kw)
    with pytest.raises((ValueError, RuntimeError)):
        model.warmup(TIMES, dict(p, tE=0.))
    assert model.options.finite_source_backend == "algebraic_boundary"
    report = model.warmup(TIMES[1:4], p)
    assert report.all_calibrated and model._matching_warmup(TIMES[1:4], p)
    assert model.options.finite_source_backend == "default"
    model.clear_warmup()
    assert model.options.finite_source_backend == "algebraic_boundary"


@pytest.mark.parametrize("reference", [0., 7500.])
@pytest.mark.parametrize("mode,extra", [MODES[1], MODES[3]])
def test_source_orbit_projection_tracks_reference_and_changed_grid(mode, extra, reference):
    p, kw = configuration(mode, extra, "kepler")
    model = curve({**kw, "t_ref": reference})
    epochs = TIMES[[2, 1, 3, 1]].copy()
    local = np.random.default_rng(47).normal(size=(len(epochs), 5))

    def weighted_geometry(params):
        geo = model.finite_source_geometry(epochs, params)
        return (local[:, 0]*geo.source_x + local[:, 1]*geo.source_y
                + local[:, 2]*params["rho"] + local[:, 3]*geo.mass_ratio
                + local[:, 4]*geo.separation)

    for _ in range(2):
        epochs[1] += .3
        p["t0"] += .15
        names, gradients, valid = model._map_algebraic_trajectory_gradients(
            epochs, p, dict(local_gradients=local, gradient_valid=np.ones(len(epochs), bool)))
        assert valid.all()
        for key in ("t0", "piEN", "piEE", "xi_1", "w2"):
            param = "inc_xa" if key == "w2" and "inc_xa" in p else key
            h = 1.e-5 if key == "t0" else 1.e-6
            plus, minus = [weighted_geometry({**p, param: p[param]+sign*h}) for sign in (1, -1)]
            np.testing.assert_allclose(gradients[:, names.index(key)], (plus-minus)/(2*h),
                                       rtol=1.e-5, atol=2.e-7)


@pytest.mark.parametrize("index,epochs", [(1, [9, 10]), (2, [11]), (3, [8, 9])])
def test_static_lens_retries_source_orbit_limb_derivatives(index, epochs):
    p, kw = configuration(*MODES[index], "static")
    times = 7500. + np.linspace(-7., 7., 101)
    result = curve(kw)(times, p, with_gradient=True, with_diagnostics=True)
    assert result.value_converged.all() and result.gradient_valid.all()
    reference = curve(kw, 1.e-7)
    for h in (1.e-6, 5.e-7):
        plus, minus = [reference(times[epochs], {**p, "rho": p["rho"]+sign*h})
                       for sign in (1, -1)]
        assert plus.value_converged.all() and minus.value_converged.all()
        expected = (plus.magnifications-minus.magnifications)/(2*h)
        measured = result.gradients[epochs, result.gradient_parameters.index("rho")]
        np.testing.assert_allclose(measured, expected, rtol=1.e-5, atol=1.e-5)
