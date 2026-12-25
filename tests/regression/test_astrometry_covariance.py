"""Flux-normalized image covariance and its first derivatives."""

import numpy as np
import pytest

import lcbinint as lc


PARAMS = dict(t0=.01, tE=1.5, u0=.12, alpha=.4, q=.12, s=1.12, rho=.012)


def image_samples(x, y, params, coordinates):
    table = lc.ImagePlane(q=params["q"], s=params["s"], x=x, y=y,
                          coordinates=coordinates).image_table()
    return np.column_stack((table["x"], table["y"])), table["magnification"]


def central_moment(points, flux):
    # Directly centre every image. The unknown pole translation cancels.
    offsets = points - np.average(points, axis=0, weights=flux)
    return (offsets.T * flux) @ offsets / flux.sum()


@pytest.mark.parametrize("q", [.1, 1., 4.])
@pytest.mark.parametrize("coordinates", ["vbm", "center_of_mass"])
def test_point_covariance(q, coordinates):
    params = dict(q=q, s=1.12, u0=.1, rho=0.)
    points, flux = image_samples(.2, .1, params, coordinates)
    curve = lc.LightCurve(options=lc.Options(coordinates=coordinates))
    r = curve(.2, params, with_astrometry=True, moment_order=2, with_gradient=True)
    assert r.gradient_valid[0] and r.method[0] == 0
    np.testing.assert_allclose(r.covariance[0], central_moment(points, flux), atol=2e-12, rtol=2e-12)
    np.testing.assert_array_equal(r.covariance_gradients[..., 4], 0.)
    np.testing.assert_array_equal(r.covariance_error, 0.)


@pytest.mark.parametrize("limb", [0., .45, 1.])
def test_extended_covariance_from_individual_images(limb):
    # Integrate point images over the source with a Gaussian rule in mu.
    # This includes the scatter of point centroids across the source.
    params = dict(q=.12, s=1.12, u0=.27, rho=.02)
    curve = lc.LightCurve(options=lc.Options(coordinates="center_of_mass"), ld_c=limb)
    t = .32
    nodes, weights = np.polynomial.legendre.leggauss(10)
    samples, fluxes = [], []
    for mu, weight in zip(.5*(1 + nodes), weights):
        for phase in np.arange(24) * np.pi/12:
            d = params["rho"] * np.sqrt(1 - mu**2) * np.exp(1j*phase)
            xy, flux = image_samples(t + d.real, params["u0"] + d.imag, params, "center_of_mass")
            samples.append(xy)
            fluxes.append(flux * weight * mu * (1 - limb + limb*mu))
    expected = central_moment(np.vstack(samples), np.concatenate(fluxes))
    for exact in (False, True):
        r = curve.astrometry(t, params, moment_order=2, exact=exact, tol=1e-6)
        assert r.value_converged[0] and r.method[0] == (2 if exact else 1)
        np.testing.assert_allclose(r.covariance[0], expected, atol=3e-8, rtol=3e-8)


@pytest.mark.parametrize("coordinates", ["vbm", "center_of_mass"])
@pytest.mark.parametrize("limb", [0., .45, 1.])
def test_covariance_partials_and_error(coordinates, limb):
    curve = lc.LightCurve(options=lc.Options(coordinates=coordinates), ld_c=limb)
    t = np.array([-.3, .002, .3, .72])
    for exact in (False, True):
        r = curve.astrometry(t, PARAMS, moment_order=2, with_gradient=True, exact=exact)
        assert r.gradient_valid.all()
        assert r.covariance.shape == r.covariance_error.shape == (4, 2, 2)
        assert r.covariance_gradients.shape == r.covariance_gradient_error.shape == (4, 2, 2, 7)
        assert r.centroid_error.shape == (4, 2)
        assert np.linalg.eigvalsh(r.covariance).min() > 0
        for a in (r.covariance, r.covariance_gradients, r.covariance_error,
                  r.covariance_gradient_error):
            np.testing.assert_array_equal(a, a.swapaxes(1, 2))
        for error in (r.covariance_error, r.covariance_gradient_error):
            assert np.isfinite(error).all() and (error >= 0.).all() and error.max() > 0.
        for j, key in enumerate(r.gradient_parameters):
            h = 1.e-6
            plus, minus = (curve.astrometry(t, PARAMS, **{key: PARAMS[key]+delta},
                                            moment_order=2, exact=True, tol=1e-5)
                           for delta in (h, -h))
            assert plus.value_converged.all() and minus.value_converged.all()
            fd = (plus.covariance - minus.covariance)/(2*h)
            np.testing.assert_allclose(r.covariance_gradients[..., j], fd,
                                       atol=4e-6, rtol=4e-6, err_msg=key)


def test_covariance_opt_in_and_failures():
    curve = lc.LightCurve()
    r = curve.astrometry(.2, PARAMS)
    assert r.covariance is None and r.covariance_error is None
    assert r.covariance_gradients is None and r.covariance_gradient_error is None
    empty = curve.astrometry([], PARAMS, moment_order=2, with_gradient=True)
    assert empty.covariance.shape == (0, 2, 2)
    assert empty.covariance_gradients.shape == (0, 2, 2, 7)
    for order in (0, True, 1.5, 3):
        with pytest.raises(ValueError, match="moment_order"):
            curve.astrometry(.2, PARAMS, moment_order=order)
    with pytest.raises(NotImplementedError, match="binary"):
        lc.LightCurve(lens="triple").astrometry(.2, PARAMS, moment_order=2)
    bad = curve.astrometry([-.12, 0., .12], s=2., q=1., rho=0.,
                           moment_order=2, with_gradient=True)
    np.testing.assert_array_equal(bad.gradient_valid, [True, False, True])
    assert np.isnan(bad.covariance[1]).all()
    assert np.isinf(bad.covariance_error[1]).all()
    assert np.isinf(bad.covariance_gradient_error[1]).all()


def test_covariance_jax_orbit_and_jacobians():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    curve = lc.LightCurve(options=lc.Options(jax=True), orbital_motion="circular",
                          t_ref=.1, ld_c=.45)
    params = dict(PARAMS, g1=.011, g2=-.005, g3=.009)
    t = np.array([-.3, .002, .3])
    result = jax.jit(lambda g: curve.astrometry(t, params, g2=g, moment_order=2,
                                                with_gradient=True))(params["g2"])
    assert result.gradient_valid.all()
    assert np.isfinite(result.covariance_gradient_error).all()
    i = result.gradient_parameters.index("g2")

    def covariance(g):
        return curve.astrometry(t, params, g2=g, moment_order=2).covariance

    grad = result.covariance_gradients[..., i]
    for diff in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(jax.jit(diff(covariance))(params["g2"]), grad,
                                   rtol=1e-9, atol=1e-9)
    h = 1.e-6
    fd = (covariance(params["g2"]+h) - covariance(params["g2"]-h))/(2*h)
    np.testing.assert_allclose(grad, fd, atol=1e-5, rtol=1e-5)


def test_large_source_direct_image_plane_integral():
    # Integrate brightness on a Cartesian image grid, independently of the
    # radial roots, contour derivatives and disk continuation in the solver.
    q, s, rho = .12, 1.12, .3
    curve = lc.LightCurve(options=lc.Options(coordinates="center_of_mass"), ld_c=1.)
    r = curve.astrometry(.1, u0=.15, q=q, s=s, rho=rho, moment_order=2,
                         with_gradient=True, exact=True, tol=1e-5)
    assert r.gradient_valid[0] and r.method[0] == 2
    n = 1024
    grid = (np.arange(n) + .5) * (4./n) - 2.
    sums = np.zeros(6)
    for i in range(0, n, 64):
        z = grid[None, :] + 1j * grid[i:i+64, None]
        w = z - (1/(z.conj() + s*q/(1+q)) + q/(z.conj() - s/(1+q)))/(1+q)
        intensity = np.sqrt(np.maximum(0., 1 - np.abs(w - (.1 + .15j))**2/rho**2))
        x, y = z.real, z.imag
        sums += [np.sum(intensity * v) for v in (1., x, y, x*x, x*y, y*y)]
    sums /= sums[0]
    ref = sums[[3, 4, 4, 5]].reshape(2, 2) - np.outer(sums[1:3], sums[1:3])
    np.testing.assert_allclose(r.covariance[0], ref, atol=1e-5, rtol=0.)


@pytest.mark.parametrize("order", [1, 2])
def test_batch_continuation_matches_independent_solves(order):
    # Reversals, duplicate epochs, a large jump, a lens change and a
    # caustic crossing should all agree with fresh centre image solves.
    t = np.linspace(-.27, .27, 129)
    z = -(t + .045j) * np.exp(.56j)
    x = np.array([[w.real, w.imag, .01, .1, 1.1] for w in z])
    x[16:28, 4] += .002
    x[26:40, 3] += .0001
    x = np.concatenate([x, x[::-1], x[[13, 90, 13]]])

    def evaluate(points):
        return lc._native._astrometry(points, .45, 1e-4, True, False, order)

    batched, _, status = evaluate(x)
    assert status[:, 1].all()
    independent = [evaluate(row[None]) for row in x]
    assert all(check[0, 1] for _, _, check in independent)
    reference = np.concatenate([y for y, _, _ in independent])
    np.testing.assert_allclose(batched, reference, rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("order", [1, 2])
@pytest.mark.parametrize("limb, geometry", [
    (.12, [.3276710168276279, .052806471272276244, .03322426844309007,
           .052989036908619905, 1.575390410941716]),
    (.6, [-.026509279221354962, -.2761465053000034, .029283791416459294,
          1.1134357724600386, 1.2582694411726236]),
])
def test_disk_partial_angular_cancellation(order, limb, geometry):
    # The leading radial and angular errors can cancel in a comparison
    # of two disk rules near a caustic. Check every partial on both sides
    # of q=1 against the angular solver with a tighter tolerance.
    x = np.array([geometry])
    evaluate = lc._native._astrometry
    y, _, status = evaluate(x, limb, 1e-4, True, False, order)
    ref, _, check = evaluate(x, limb, 1e-5, True, True, order)
    assert status[0, 1] and check[0, 1]
    np.testing.assert_allclose(y, ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("limb", [0., .45, 1.])
def test_disk_and_fold_covariance_partials(limb):
    # Cover small and large disk corrections, folds and isolated pairs.
    # Use a separate value-only angular integration for the differences.
    t = np.linspace(-.27, .27, 129)[[0, 33, 63, 84, 99, 128]]
    z = -(t + .045j) * np.exp(.56j)
    x = np.array([[w.real, w.imag, .01, .1, 1.1] for w in z])
    evaluate = lc._native._astrometry
    y, _, status = evaluate(x, limb, 1e-4, True, False, 2)
    assert status[:, 1].all()
    assert set(status[:, 2]) == {1, 2}
    for j in range(5):
        h = 1e-7
        delta = np.zeros_like(x)
        delta[:, j] = h
        plus, _, sp = evaluate(x + delta, limb, 1e-6, False, True, 2)
        minus, _, sm = evaluate(x - delta, limb, 1e-6, False, True, 2)
        assert sp[:, 0].all() and sm[:, 0].all()
        fd = (plus[:, 0] - minus[:, 0]) / (2*h)
        np.testing.assert_allclose(y[:, j+1], fd, atol=1e-4, rtol=1e-4)


def test_tiny_source_tangent_failure_preserves_values():
    # Very narrow limb interval near the planetary cusp. A tangent failure
    # must not invalidate the primal, even with the angular rule forced.
    x = np.array([[.6871753586440326, -3.047344038889349e-25, 1e-5, 1e-6, 1.4]])
    f = lc._native._astrometry
    y, _, status = f(x, .45, 1e-5, True, True, 2)
    ref, _, check = f(x, .45, 1e-5, False, True, 2)
    assert status[0, 0] and check[0, 0]
    np.testing.assert_allclose(y[0, 0], ref[0, 0], atol=1e-5, rtol=1e-5)
    if not np.isfinite(y[0, 1:]).all():
        assert not status[0, 1]


@pytest.mark.parametrize("q", [.001, .1, 4.])
def test_moving_separation_and_reversal(q):
    t = np.linspace(-.27, .27, 129)
    z = -(t + .045j) * np.exp(.56j)
    x = np.column_stack((z.real, z.imag, np.full_like(t, .01),
                         np.full_like(t, q), 1.1 + .08*t))
    f = lc._native._astrometry

    def evaluate(points):
        return f(points, .45, 1e-4, True, False, 2)

    rows = [evaluate(row[None]) for row in x]
    ref = np.concatenate([r[0] for r in rows])
    flags = np.concatenate([r[2][:, :2] for r in rows])
    assert flags.all()
    for step in (1, -1):
        y, _, status = evaluate(x[::step])
        np.testing.assert_array_equal(status[:, :2], flags[::step])
        np.testing.assert_allclose(y, ref[::step], rtol=1e-7, atol=1e-7)


def test_parallax_orbit_numpy_and_jit():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    event = dict(orbital_motion="circular", parallax=True, t_ref=10063.7,
                 sky=lc.obs.SkyCoord(269.4084583, -28.6412583))
    p = dict(PARAMS, t0=10063.8, tE=18., piEN=.018, piEE=.042,
             g1=.011, g2=-.005, g3=.009, u0=.45, rho=.002)
    t = np.linspace(10061., 10066., 65)
    curve = lc.LightCurve(options=lc.Options(coordinates="vbm"), **event)
    traced = lc.LightCurve(options=lc.Options(coordinates="vbm", jax=True), **event)
    call = jax.jit(lambda times, q: traced.astrometry(
        times, p, q=q, moment_order=2, with_gradient=True))
    for q, times in ((.12, t), (.14, t[::-1])):
        r = curve.astrometry(times, p, q=q, moment_order=2, with_gradient=True)
        other = call(times, q)
        assert r.gradient_valid.all() and other.gradient_valid.all()
        for field in ("covariance", "covariance_gradients", "covariance_error",
                      "covariance_gradient_error", "centroid_gradients"):
            np.testing.assert_allclose(getattr(r, field), getattr(other, field),
                                       atol=1e-8, rtol=1e-8)
        for key in ("piEN", "g1"):
            j = r.gradient_parameters.index(key)
            # The orbit is sharply curved here. Use a shorter g1 step and
            # hold the integral on the angular route on both sides.
            h = 1.e-7 if key == "g1" else 1.e-6
            plus, minus = (curve.astrometry(times, p, q=q, moment_order=2, exact=True,
                                            tol=1e-5, **{key: p[key]+d}) for d in (h, -h))
            assert plus.value_converged.all() and minus.value_converged.all()
            fd = (plus.covariance - minus.covariance)/(2*h)
            np.testing.assert_allclose(r.covariance_gradients[..., j], fd,
                                       atol=2e-6, rtol=2e-6)


def test_xallarap_inclination_alias_gradient():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    p = dict(PARAMS, period_xa=12., inc_xa=.6, xi_1=.006, xi_2=-.003, tE=30.)
    t = np.array([-6.3, -3.2, 2.6, 6.8])
    for traced in (False, True):
        curve = lc.LightCurve(options=lc.Options(coordinates="vbm", jax=traced),
                              xallarap="circular_elements", t_ref=.5)
        r = curve.astrometry(t, p, moment_order=2, with_gradient=True)
        assert r.gradient_valid.all()
        h = 1.e-6
        plus, minus = (curve.astrometry(t, p, moment_order=2, inc_xa=p["inc_xa"]+d)
                       for d in (h, -h))
        fd = (plus.covariance - minus.covariance)/(2*h)
        assert np.max(np.abs(fd)) > 1e-6
        np.testing.assert_allclose(r.covariance_gradients[..., r.gradient_parameters.index("w2")],
                                   fd, atol=2e-5, rtol=2e-5)


def test_jit_empty_and_invalid_batch_rows():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    curve = lc.LightCurve(options=lc.Options(jax=True))

    def call(q, t):
        return curve.astrometry(t, PARAMS, q=q, moment_order=2, with_gradient=True)

    assert jax.jit(call)(.1, np.empty(0)).covariance.shape == (0, 2, 2)
    t = np.array([-.3, .002, .3])
    result = jax.jit(jax.vmap(call, (0, None)))(np.array([.1, -.1, .2]), t)
    assert result.gradient_valid[0].all() and result.gradient_valid[2].all()
    assert not result.gradient_valid[1].any()
    assert np.isnan(result.covariance[1]).all()
    assert np.isinf(result.covariance_gradient_error[1]).all()
