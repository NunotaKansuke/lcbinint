"""Astrometric first moments, frame transforms and transported tangents."""

import numpy as np
import pytest
import lcbinint as lc


def parameters(lens, rho=.012):
    params = dict(t0=.01, tE=1.5, u0=.12, alpha=.4, q=.12, s=1.12, rho=rho)
    if lens == "triple":
        params.update(q2=.02, sep2=.6, ang=1.3)
    return params


@pytest.mark.parametrize("q", [.1, 1., 4.])
@pytest.mark.parametrize("coordinates", ["vbm", "center_of_mass"])
def test_point_image_weights_and_origin(q, coordinates):
    s = 1.12
    plane = lc.ImagePlane(q=q, s=s, x=.2, y=.1, coordinates=coordinates)
    table = plane.image_table()
    # The binary image table has its origin at a lens pole.
    ratio = 1/q if coordinates == "vbm" else q
    pole = s / (1 + ratio) if ratio < 1 else -s * ratio / (1 + ratio)
    z = table["x"] + pole + 1j * table["y"]
    expected = np.average(z, weights=table["magnification"])
    curve = lc.LightCurve(options=lc.Options(coordinates=coordinates))
    r = curve(.2, q=q, s=s, u0=.1, rho=0., with_astrometry=True, with_gradient=True)
    assert isinstance(r, lc.AstrometryResult)
    assert r.method[0] == 0 and r.gradient_valid[0]
    np.testing.assert_allclose(r.magnifications, table["magnification"].sum(), rtol=1e-12)
    np.testing.assert_allclose(r.centroid[0], [expected.real, expected.imag], atol=1e-12)
    np.testing.assert_allclose(r.shift, r.centroid - r.source)
    np.testing.assert_array_equal(r.centroid_gradients[:, :, 4], 0.)


@pytest.mark.parametrize("x,y,rho,reference", [
    (.1, .15, .15, [5.507095256, .190341767, .011993664]),
    (.1, .15, .3, [5.736545900, .070212610, .063851302]),
    (-.11, .015, .02, [17.748951115, -.898505950, .409652693]),
])
def test_binary_finite_references(x, y, rho, reference):
    # Independent VBMicrolensing BinaryMag2, astrometry=True, Tol=1e-7.
    curve = lc.LightCurve(options=lc.Options(coordinates="center_of_mass"))
    result = curve.astrometry([x], q=.12, s=1.12, rho=rho, u0=y,
                              exact=True, with_gradient=True)
    assert result.value_converged[0]
    assert result.method[0] == 2
    np.testing.assert_allclose(np.r_[result.magnifications, result.centroid[0]],
                               reference, atol=3e-7, rtol=1e-7)


def test_triple_finite_reference():
    # Independent VBMicrolensing MultiMag2, Singlepoly, Tol=1e-7.
    # Poles (0, 1, -.4+.6i), masses (.72, .2, .08), source .1+.15i.
    curve = lc.LightCurve(lens="triple", options=lc.Options(coordinates="vbm"))
    origin = .2 / .92
    result = curve.astrometry([origin - .1], s=1., q=.2/.72, q2=.08/.72,
                              sep2=np.hypot(.4, .6), ang=np.arctan2(.6, -.4),
                              u0=-.15, rho=.15, exact=True, with_gradient=True)
    assert result.gradient_valid[0]
    np.testing.assert_allclose(result.magnifications, 8.398377195, atol=1e-7)
    np.testing.assert_allclose(result.centroid[0], [origin + .187982905, .010727709],
                               atol=1e-7)


@pytest.mark.parametrize("lens", ["binary", "triple"])
@pytest.mark.parametrize("coordinates", ["center_of_mass", "vbm"])
@pytest.mark.parametrize("limb", [0., .45])
def test_angular_derivatives(lens, coordinates, limb):
    params = parameters(lens)
    times = np.array([-.3, .002, .3])
    curve = lc.LightCurve(lens=lens, limb_darkening=lc.LimbDarkening.linear(limb),
                          options=lc.Options(coordinates=coordinates, tol=1e-6, reltol=1e-6,
                                             finite_source_backend="algebraic_boundary"))
    result = curve.astrometry(times, params, exact=True, with_gradient=True, tol=1e-4)
    assert result.gradient_valid.all()
    np.testing.assert_allclose(result.magnifications, curve(times, params).magnifications,
                               rtol=3e-6, atol=3e-6)
    h = 1e-6
    for j, name in enumerate(result.gradient_parameters):
        pair = [curve.astrometry(times, {**params, name: params[name] + delta},
                                 tol=1e-4, exact=True) for delta in [h, -h]]
        for field, grad in [("shift", "shift_gradients"), ("centroid", "centroid_gradients"),
                            ("magnifications", "gradients")]:
            fd = (getattr(pair[0], field) - getattr(pair[1], field)) / (2*h)
            np.testing.assert_allclose(getattr(result, grad)[..., j], fd,
                                       rtol=3e-6, atol=3e-6, err_msg=name)


@pytest.mark.parametrize("lens", ["binary", "triple"])
def test_smooth_limb_disk_against_direct_source_average(lens):
    curve = lc.LightCurve(lens=lens, limb_darkening=lc.LimbDarkening.linear(.6))
    p = dict(parameters(lens, .002), t0=0., tE=1., alpha=0., u0=.53)
    r = curve.astrometry([.72], p, with_gradient=True)
    assert r.method[0] == 1 and r.gradient_valid[0]
    # Independent integration in the source plane using mu=cos(gamma).
    t, weights = np.polynomial.legendre.leggauss(8)
    mu = (1+t)/2
    weights *= mu * (.4 + .6*mu)
    total = np.zeros(3)
    for phi in np.arange(16)*np.pi/8:
        offsets = p["rho"] * np.sqrt(1-mu**2) * np.exp(1j*phi)
        for offset, w in zip(offsets, weights):
            a = curve.astrometry([.72 + offset.real], p, u0=.53 + offset.imag, rho=0.)
            total += w * a.magnifications[0] * np.r_[1., a.centroid[0]]
    np.testing.assert_allclose(r.centroid[0], total[1:] / total[0], atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(r.magnifications[0], total[0] / weights.sum() / 16, rtol=1e-10)
    ref = curve.astrometry([.72], p, with_gradient=True, exact=True)
    np.testing.assert_allclose(r.shift_gradients, ref.shift_gradients, atol=1e-7, rtol=1e-7)


@pytest.mark.parametrize("lens", ["binary", "triple"])
def test_jax_trajectory_and_pullback(lens):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    extra = dict(orbital_motion="circular", t_ref=.1) if lens == "binary" else {}
    curve = lc.LightCurve(lens=lens, options=lc.Options(jax=True), **extra)
    params = parameters(lens)
    if extra:
        params.update(g1=.011, g2=-.005, g3=.009)
    t = np.array([-.3, .002, .3])
    result = curve.astrometry(t, params, with_gradient=True)
    assert result.gradient_valid.all()
    key = "g2" if extra else "ang"
    i = result.gradient_parameters.index(key)

    def shift(x):
        return curve.astrometry(t, {**params, key: x}).shift

    for diff in [jax.jacrev, jax.jacfwd]:
        np.testing.assert_allclose(jax.jit(diff(shift))(params[key]),
                                   result.shift_gradients[..., i], atol=2e-9, rtol=2e-9)
    h = 1e-6
    fd = (shift(params[key] + h) - shift(params[key] - h)) / (2*h)
    np.testing.assert_allclose(result.shift_gradients[..., i], fd, atol=2e-5, rtol=2e-5)


def test_validation_and_empty():
    curve = lc.LightCurve()
    assert curve.astrometry([], parameters("binary")).centroid.shape == (0, 2)
    with pytest.raises(NotImplementedError):
        curve.astrometry([.1], parameters("binary"), limb_darkening_d=.1)
    with pytest.raises(ValueError):
        curve.astrometry([.1], parameters("binary"), tol=-1)
    with pytest.raises(KeyError):
        curve.astrometry([.1], typo=1.)


def test_singular_point_does_not_erase_neighbouring_epochs():
    # Equal masses at separation two put a critical image at the origin.
    curve = lc.LightCurve()
    with np.errstate(invalid="raise"):
        r = curve.astrometry([-.12, 0., .12], s=2., q=1., rho=0., with_gradient=True)
    np.testing.assert_array_equal(r.method, [0, -1, 0])
    np.testing.assert_array_equal(r.value_converged, [True, False, True])
    np.testing.assert_array_equal(r.gradient_valid, [True, False, True])
    assert np.isnan(r.centroid[1]).all()
    np.testing.assert_allclose(r.shift[0], -r.shift[-1], atol=1e-12)


def test_shared_axis_contacts_with_limb_darkening():
    curve = lc.LightCurve(options=lc.Options(coordinates="center_of_mass"), ld_c=.45)
    p = dict(q=.12, s=1.12, rho=.15, u0=.15)
    result = curve.astrometry([.1], p, exact=True, with_gradient=True)
    assert result.gradient_valid[0]
    h = 2e-6
    for key in ("rho", "u0"):
        left, right = [curve.astrometry([.1], p, exact=True, **{key: p[key]+u})
                       for u in (-h, h)]
        fd = (right.shift - left.shift) / (2*h)
        i = result.gradient_parameters.index(key)
        np.testing.assert_allclose(result.shift_gradients[..., i], fd, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("lens,epochs", [
    ("binary", [50, 88, 100, 128]),
    ("triple", [18, 48, 64]),
])
@pytest.mark.parametrize("limb", [0., .45, 1.])
def test_disk_refinement_matches_angular_tangents(lens, epochs, limb):
    # Exercise the higher-order smooth rules between the cheap central
    # approximation and a caustic crossing. Check the radius response and
    # all translated and rotated derivatives in the caller's coordinates.
    triple = lens == "triple"
    t = np.linspace(-.27, .27, 71 if triple else 161)[epochs]
    curve = lc.LightCurve(lens=lens, options=lc.Options(coordinates="vbm"), ld_c=limb)
    p = dict(t0=0., tE=1., u0=.045, alpha=.56, s=1.1, q=.1, rho=.01)
    if triple:
        p.update(sep2=.67, q2=.02, ang=1.3)
    r = curve.astrometry(t, p, with_gradient=True, tol=1e-4)
    ref = curve.astrometry(t, p, with_gradient=True, exact=True, tol=1e-5)
    assert r.gradient_valid.all() and ref.gradient_valid.all()
    assert np.any((r.method == 1) & (r.nodes > 23))
    for field in ("magnifications", "centroid", "shift"):
        np.testing.assert_allclose(getattr(r, field), getattr(ref, field),
                                   rtol=2e-6, atol=2e-6)
    for field in ("gradients", "centroid_gradients", "shift_gradients"):
        np.testing.assert_allclose(getattr(r, field), getattr(ref, field),
                                   rtol=1e-4, atol=1e-4)


def test_nearby_disk_value_rejects_angular_alias():
    # A strongly darkened source probes cancellation between the two
    # embedded angular rules. Force the independent angular chart as a check.
    curve = lc.LightCurve(options=lc.Options(coordinates="center_of_mass"), ld_c=1.)
    p = dict(tE=1., u0=-.0134847315, rho=.0126802085, q=.000399928965, s=.966518456)
    t = [.104412831]
    reference = curve.astrometry(t, p, exact=True, tol=1e-5)
    estimate = curve.astrometry(t, p, tol=1e-4)
    assert reference.value_converged.all() and estimate.value_converged.all()
    np.testing.assert_allclose(estimate.centroid, reference.centroid, atol=3e-6, rtol=0.)


def test_faint_triple_limb_arc_precision():
    # A very narrow arc near the third lens loses the sign of the limb
    # argument in double precision. Check every local tangent against disk
    # integration, which does not locate angular endpoints.
    geometry = np.array([[
        .18296657351114207, -.9886375710941064, .0004622088648815647,
        .013266260489872374, .0005074959081972299, .7219778282826828,
        1.7175596336867454, -.35817675478466887,
    ]])
    disk, _, status = lc._native._astrometry(geometry, .45, 1e-5, True, False)
    arc, _, checked = lc._native._astrometry(geometry, .45, 1e-5, True, True)
    assert status[0, 1] and status[0, 2] == 1
    assert checked[0, 1] and checked[0, 2] == 2
    np.testing.assert_allclose(arc, disk, rtol=1e-7, atol=1e-7)


def test_small_binary_source_radius_error():
    geometry = np.array([[
        -.018890445802002134, -.0047172245331288075, .0007475650411172906,
        .0006908237933875451, 1.3558543641840881,
    ]])
    disk, _, status = lc._native._astrometry(geometry, 1., 1e-5, True, False)
    arc, _, checked = lc._native._astrometry(geometry, 1., 1e-5, True, True)
    assert status[0, 1] and status[0, 2] == 1
    assert checked[0, 1] and checked[0, 2] == 2
    np.testing.assert_allclose(arc, disk, rtol=1e-6, atol=1e-6)
    # A strict tangent retry may exhaust radial precision. Retain the
    # converged primal result even if this tangent is rejected.
    strict, _, info = lc._native._astrometry(geometry, 1., 1e-6, True, True)
    assert info[0, 0]
    np.testing.assert_allclose(strict[0, 0], disk[0, 0], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("limb", [0., .45, 1.])
def test_binary_disk_and_isolated_sector_partials(limb):
    # The first two epochs need the deepest disk rule. The others include
    # isolated pairs and a change in the number of occupied sectors.
    t = np.linspace(-.27, .27, 129)[[79, 81, 82, 85, 92]]
    z = -(t + .045j) * np.exp(.56j)
    x = np.array([[w.real, w.imag, .01, .1, 1.1] for w in z])
    evaluate = lc._native._astrometry
    y, _, status = evaluate(x, limb, 1e-4, True, False)
    assert status[:, 1].all()
    np.testing.assert_array_equal(status[:, 2], [1, 1, 2, 2, 2])
    assert (status[:2, 3] > 55).all()
    h = 1e-6
    for j, delta in enumerate(h * np.eye(5)):
        plus, _, vp = evaluate(x + delta, limb, 1e-6, False, True)
        minus, _, vm = evaluate(x - delta, limb, 1e-6, False, True)
        assert vp[:, 0].all() and vm[:, 0].all()
        fd = (plus[:, 0] - minus[:, 0]) / (2*h)
        np.testing.assert_allclose(y[:, j+1], fd, atol=1e-6, rtol=1e-6)


def test_binary_disk_radius_defect_near_caustic():
    # The two lower ring rules partly cancel the radius derivative defect.
    x = np.array([[.02054944971325095, .1619702653624948, .015288472043236427,
                   .3666897645506376, 1.3705533631641695]])
    y, _, status = lc._native._astrometry(x, 0., 1e-5, True, False)
    ref, _, checked = lc._native._astrometry(x, 0., 1e-6, True, True)
    assert status[0, 1] and checked[0, 1]
    np.testing.assert_allclose(y, ref, atol=1e-5, rtol=1e-5)


def test_triple_tangent_endpoint_and_refinement_budget():
    # A large source requiring a second pass, a high-magnification arc,
    # and a near-tangent endpoint whose double residual loses precision.
    x = np.array([
        [.01327628999551218, -.01126969979413099, .05483464424076684,
         .0050708891723095575, .0037621673181835883, .8577484508092109,
         .5709475203483159, .9294241231038743],
        [.016449582994142748, -.0026822137736221717, .005679032278656822,
         .02065644389334784, .005253646374343074, 1.2958415076907006,
         .9139519232255054, 1.1358847742619236],
        [.009013091178791057, .007079806205528536, .020809008251827656,
         .0039005860568949963, .0005082383809736276, 1.690862192067136,
         .21740174026438705, -.15021422950026037],
    ])
    evaluate = lc._native._astrometry
    y, _, status = evaluate(x, .72, 1e-4, True, False)
    ref, _, checked = evaluate(x, .72, 1e-5, True, True)
    assert status[:, 1].all() and checked[:, 1].all()
    np.testing.assert_allclose(y, ref, atol=1e-5, rtol=1e-5)


def test_distant_small_binary_at_strict_tolerance():
    x = np.array([[.15768573637653127, -3.63081015036267, .0003997434898579217,
                   .679406951401548, 1.7715663695492077]])
    evaluate = lc._native._astrometry
    disk, _, status = evaluate(x, .12, 1e-5, True, False)
    arc, _, checked = evaluate(x, .12, 1e-5, True, True)
    assert status[0, 1] and checked[0, 1]
    np.testing.assert_allclose(arc, disk, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("order", [1, 2])
def test_binary_false_agreement_of_disk_rules(order):
    # Two successive disk rules agree to 3e-6 relative here while both
    # miss the flux by 1.5e-4. Independently sum the point images on a
    # Gaussian grid in mu and 48 azimuths to check the accepted flux.
    geometry = np.array([[.041326424759289604, -.00041939187895356013,
                          .0012073605136147213, .00041466354956634177, .8971814803573614]])
    evaluate = lc._native._astrometry
    y, _, status = evaluate(geometry, .45, 1e-4, False, False, order)
    ref, _, check = evaluate(geometry, .45, 1e-5, True, True, order)
    assert status[0, 0] and check[0, 1]
    np.testing.assert_allclose(y[0, 0], ref[0, 0], rtol=1e-4, atol=1e-4)
    x, y0, rho, q, s = geometry[0]
    nodes, weights = np.polynomial.legendre.leggauss(24)
    flux = 0.
    for mu, weight in zip(.5*(1+nodes), weights):
        for k in range(48):
            w = rho * np.sqrt(1-mu*mu) * np.exp(2j*np.pi*k/48)
            image = lc.ImagePlane(q=q, s=s, x=x+w.real, y=y0+w.imag,
                                  coordinates="center_of_mass").image_table()
            flux += weight * mu * (.55 + .45*mu) * image["magnification"].sum()
    np.testing.assert_allclose(ref[0, 0, 0], flux / (48 * (1-.45/3)), rtol=1e-9)


def triple_track(times, u0, rho):
    z = -(times + 1j*u0) * np.exp(.56j)
    return np.array([[w.real+.1, w.imag, rho, .1/1.12, .02/1.12, 1.1,
                      .67*np.cos(1.3), .67*np.sin(1.3)] for w in z])


@pytest.mark.parametrize("partials", [False, True])
def test_triple_continuation_and_geometry_changes(partials):
    # Include smooth paths in both directions, a caustic crossing and
    # changes of each mass and pole coordinate within a single batch.
    smooth = triple_track(np.linspace(-.5, .5, 51), .45, .002)
    cross = triple_track(np.linspace(-.27, .27, 41), .045, .01)
    changes = smooth[:10].copy()
    for j in range(5):
        changes[2*j:2*j+2, j+3] += .0001
    x = np.concatenate([smooth, cross, smooth[::-1], changes, changes[::-1]])
    evaluate = lc._native._astrometry
    y, _, info = evaluate(x, .45, 1e-4, partials, False)
    assert info[:, int(partials)].all()
    assert set(info[:, 2]) == {1, 2}
    fresh = [evaluate(row[None], .45, 1e-4, partials, False) for row in x]
    assert all(s[0, int(partials)] for _, _, s in fresh)
    np.testing.assert_allclose(y, np.concatenate([r for r, _, _ in fresh]),
                               atol=1e-7, rtol=1e-7)


@pytest.mark.parametrize("limb", [.45, 1.])
def test_triple_angular_limb_partials(limb):
    x = triple_track(np.linspace(-.27, .27, 41)[[21, 26, 30]], .045, .01)
    evaluate = lc._native._astrometry
    y, _, info = evaluate(x, limb, 1e-4, True, True)
    assert info[:, 1].all()
    h = 1e-7
    for j, delta in enumerate(h * np.eye(8)):
        plus, _, sp = evaluate(x + delta, limb, 1e-6, False, True)
        minus, _, sm = evaluate(x - delta, limb, 1e-6, False, True)
        assert sp[:, 0].all() and sm[:, 0].all()
        fd = (plus[:, 0] - minus[:, 0]) / (2*h)
        np.testing.assert_allclose(y[:, j+1], fd, atol=1e-4, rtol=1e-4, err_msg=str(j))
