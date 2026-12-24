"""Independent elliptic-orbit checks at and around the apsides."""
import math

import numpy as np
import pytest

import lcbinint as lc


def anomaly(mean, ecc):
    """Solve E - e sin E = M by bisection, with no phase reduction."""
    lo, hi = mean - abs(ecc), mean + abs(ecc)
    for _ in range(80):
        mid = (lo + hi) / 2
        if mid - ecc * math.sin(mid) < mean:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def apocenter(ar=.50075):
    # The public parameterization retains a small offset in a / r_ref.
    a = ar + 1.e-8
    ecc = 1 / a - 1
    motion = .01 / (a * math.sqrt(2*a - 1))
    times = 1 + (np.pi + np.array([.04, -.04, 0., .04 + 2*np.pi, -np.pi])) / motion
    p = dict(t0=times[0], u0=.04, tE=10., s=1., q=.1, rho=.001, alpha=.4,
             lom_ar=ar, lom_szs=0., g1=0., g2=.01, g3=0.)
    E = np.array([anomaly(motion*(t-1) - np.pi, ecc) for t in times])
    x, y = a*(ecc - np.cos(E)), -a*np.sqrt(1-ecc**2)*np.sin(E)
    return times, p, np.hypot(x, y), np.arctan2(y, x)


def lens():
    options = lc.Options(coordinates="vbm", tol=1.e-7, reltol=1.e-7)
    return lc.LightCurve(orbital_motion="kepler", t_ref=1., options=options)


@pytest.mark.parametrize("ar", [.500001, .50075, .65, 1.-1.e-8])
def test_apsis_projection_and_period(ar):
    times, p, distance, _ = apocenter(ar)
    actual = lens().finite_source_geometry(times, p)
    np.testing.assert_allclose(actual.separation, distance, rtol=2.e-10, atol=2.e-14)


def test_eccentric_lens_matches_independently_rotated_static_binary():
    times, p, distance, rotation = apocenter()
    model = lens()
    result = model(times[:1], p, with_gradient=True, with_diagnostics=True)
    assert np.all(np.isfinite(result.gradients))
    static = lc.LightCurve(options=model.options)
    params = {k: p[k] for k in ("t0", "u0", "tE", "rho", "q", "alpha", "s")}
    params.update(s=distance[0], alpha=p["alpha"] + rotation[0])
    reference = static(times[:1], params).magnifications
    for values in (result.magnifications, model(times[:1], p).magnifications):
        np.testing.assert_allclose(values, reference, rtol=2.e-7)


def test_xallarap_high_eccentricity_and_epoch_translation():
    # A short forward step from apocenter obeys H + e sin H = n dt.
    # Solve for H directly to avoid subtracting two values close to pi.
    ecc, period, h = .995, 35., 1.e-7
    phase = anomaly(2*np.pi*h, -ecc)
    minor = math.sqrt(1 - ecc**2)
    step = np.array([2*math.sin(phase/2)**2, -minor*math.sin(phase)])
    for ref in (1., 2450000.):
        time = ref + (.04 - np.pi)*period/(2*np.pi)
        cycles = (time-ref)/period
        E = anomaly(np.pi + 2*np.pi*cycles, ecc)
        deviation = np.array([1 + math.cos(E), minor*math.sin(E)]) - cycles/h*step
        expected = [(time-ref)/20., .3] + np.array([.25, -.25])*deviation
        p = dict(t0=ref, tE=20., u0=.3, s=1., q=.1, rho=.001, alpha=0.,
                 period_xa=period, ecc_xa=ecc, peri_xa=np.pi, inc_xa=np.pi/2,
                 xi_1=.25, xi_2=0.)
        model = lc.LightCurve(xallarap="orbital_elements", t_ref=ref,
                              options=lc.Options(coordinates="vbm"))
        result = model.source_trajectory([time], p)
        np.testing.assert_allclose([result.x[0], result.y[0]], expected, atol=1.e-12, rtol=0.)


def test_jax_implicit_derivatives_and_invalid_lane():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from lcbinint_jax.higher_order import _solve_kepler

    M = jnp.array([0., 1.e-12, -.04, .04, 2*np.pi+.04, 0.])
    e = jnp.array([.997, .999999, .997, .997, .997, 1.])
    E = jax.jit(_solve_kepler)(M, e)
    assert np.isnan(E[-1])
    ref = np.array([anomaly(float(m), float(k)) for m, k in zip(M[:-1], e[:-1])])
    np.testing.assert_allclose(np.sin(E[:-1]), np.sin(ref), atol=5.e-14, rtol=1.e-10)
    derivative = jax.jit(jax.vmap(jax.grad(_solve_kepler, (0, 1))))
    dM, de = derivative(M[:-1], e[:-1])
    scale = 1 / (1 - np.array(e[:-1])*np.cos(ref))
    np.testing.assert_allclose(dM, scale, rtol=3.e-10)
    np.testing.assert_allclose(de, np.sin(ref)*scale, atol=1.e-13, rtol=3.e-10)


@pytest.mark.parametrize("ar", [.50075, 1.-1.e-8])
def test_orbital_jacobian_at_apsis_and_circle(ar):
    times, p, distance, rotation = apocenter(ar)
    model = lens()
    # Contract a fixed local sensitivity with the projected orbit. This
    # isolates the trajectory derivative from the integration error budget.
    local = np.random.default_rng(17).normal(size=(times.size, 5))
    names, gradients, valid = model._map_algebraic_trajectory_gradients(
        times, p, dict(local_gradients=local, gradient_valid=np.ones(times.size, bool)))
    assert np.all(valid)

    def projected(k, step):
        geo = model.finite_source_geometry(times, {**p, k: p[k] + step})
        return (local[:, 0]*geo.source_x + local[:, 1]*geo.source_y
                + local[:, 4]*geo.separation)

    for name in ("g1", "g2", "g3", "lom_szs", "lom_ar"):
        h = 1.e-9 if name == "lom_ar" else 1.e-8
        # The exact pericenter rotates especially rapidly. Use two scales
        # to cancel the leading central-difference error.
        def diff(step):
            return (projected(name, step) - projected(name, -step))/(2*step)
        ref = (4*diff(h/2)-diff(h))/3
        np.testing.assert_allclose(gradients[:, names.index(name)], ref,
                                   atol=2.e-5, rtol=5.e-6, err_msg=name)

    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    from lcbinint_jax.higher_order import kepler_orbital_motion
    state = jax.jit(kepler_orbital_motion)(times, 1., p["alpha"], 0., .01, 0., 0., ar, 1.)
    assert np.all(state.valid)
    np.testing.assert_allclose(state.separation, distance, rtol=2.e-10, atol=2.e-14)
    np.testing.assert_allclose(np.exp(1j*(state.angle-p["alpha"])), np.exp(1j*rotation),
                               atol=2.e-10, rtol=0.)


def test_xallarap_eccentric_reference_velocity_jacobian():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from lcbinint_jax.higher_order import xallarap_offsets

    times = jnp.array([-3., 1., 15.])

    def offsets(v):
        tau, beta = xallarap_offsets(
            times, mode="orbital_elements", xi_1=.25, xi_2=.1,
            reference_time=1., period=v[0], eccentricity=v[1],
            periapsis=v[2], inclination=1.)
        return jnp.stack([tau, beta])

    params = jnp.array([35., .995, .04])
    actual = jax.jit(jax.jacrev(offsets))(params)
    step = 1.e-7
    expected = np.stack([(offsets(params + h) - offsets(params - h))/(2*step)
                         for h in step*jnp.eye(3)], axis=-1)
    np.testing.assert_allclose(actual, expected, rtol=1.e-6, atol=1.e-7)
    np.testing.assert_array_equal(actual[:, 1, :], 0.)
