"""Native binary chart selection, convergence, and physical caustic contacts."""
from dataclasses import fields, replace

import numpy as np
import pytest

import lcbinint as lc
from lcbinint.algebraic_boundary import lightcurve_magnification, lightcurve_value


PARAMS = dict(s=.8128172312067551, q=.002452972911891556, rho=.5183622785278365,
              u0=-.15986627100973821, t0=0., tE=1., alpha=0.)
TIMES = [-.009284599891722117]


def options(chart, **kwargs):
    return lc.Options(**dict({"coordinates": "vbm", "finite_source_tol": 1e-4,
                              "finite_source_reltol": 1e-4}, **kwargs),
                      binary_integration_chart=chart)


def test_narrow_planetary_images_separation_derivative():
    params = dict(s=1.02, q=1.e-5, rho=1.e-4, u0=3.e-4, alpha=.9, tE=10., t0=0.)
    times = np.linspace(-.06, .06, 161)[[70, 87]]
    model = lc.LightCurve(lens="binary", ld_c=.9, options=options(
        "angular", finite_source_tol=1.e-3, finite_source_reltol=1.e-3))
    scalar = lc.LightCurve(lens="binary", ld_c=.9, options=options(
        "angular", finite_source_tol=1.e-8, finite_source_reltol=1.e-8))
    result = model(times, params, with_gradient=True)
    assert result.value_converged.all() and result.gradient_valid.all()
    gradient = result.gradients[:, result.gradient_parameters.index("s")]
    # Much smaller steps amplify rounding in the scalar magnifications.
    for h in (8.e-4, 3.e-4):
        def at(i):
            value = scalar(times, dict(params, s=params["s"] + i*h))
            assert value.value_converged.all()
            return value.magnifications

        reference = (at(-2) - at(2) + 8*(at(1) - at(-1))) / (12*h)
        np.testing.assert_allclose(gradient, reference, rtol=2.e-6, atol=0.)


@pytest.mark.parametrize("ld", [0., .5])
@pytest.mark.parametrize("q,rho", [(1.e-4, .05), (1.e-3, .5)])
def test_broad_disk_tangents_against_tighter_scalar_stencil(ld, q, rho):
    # The scalar solver bisects panels without the gradient rule extension.
    params = dict(t0=0., tE=10., u0=-1.e-5, s=.6, alpha=.5, q=q, rho=rho)
    times = 10. * np.linspace(-.08, .08, 401)[[18, 112, 175, 200, 235, 319, 383]]
    model = lc.LightCurve(lens="binary", ld_c=ld, options=options("angular"))
    strict = lc.LightCurve(lens="binary", ld_c=ld, options=options(
        "angular", finite_source_tol=1.e-8, finite_source_reltol=1.e-8))
    result = model(times, params, with_gradient=True)
    assert result.value_converged.all() and result.support_certified.all()
    assert result.gradient_valid.all() if rho == .5 else result.gradient_valid.sum() >= 6
    for key, scale in [("rho", rho), ("q", q), ("s", rho), ("u0", rho), ("alpha", 1.)]:
        gradient = result.gradients[:, result.gradient_parameters.index(key)]
        for relative_step in (1.e-3, 3.e-4, 1.e-4):
            h = relative_step * scale

            def at(i):
                value = strict(times, {**params, key: params[key] + i*h})
                assert value.value_converged.all()
                return value.magnifications

            reference = (at(-2) - at(2) + 8*(at(1) - at(-1))) / (12*h)
            np.testing.assert_allclose(gradient, reference, rtol=1.e-5, atol=1.e-5)


@pytest.mark.parametrize("q", [1.e-4, 1.e-3])
def test_close_pair_broad_disk_keeps_central_gradient(q):
    # Starting with quarters at small lens separation can inflate the
    # accumulated derivative error despite an accurate central flux.
    params = dict(t0=0., tE=1., u0=.1*.05, s=.35, alpha=.7, q=q, rho=.05)
    model = lc.LightCurve(lens="binary", ld_c=.9, options=options("angular"))
    result = model([0.], params, with_gradient=True)
    assert result.value_converged.all() and result.support_certified.all()
    assert result.gradient_valid.all()
    assert np.isfinite(result.gradients).all()


@pytest.mark.parametrize("ld", [0., .5])
def test_curve_chart_retains_requested_solver(ld, monkeypatch):
    angular = lc.LightCurve(lens="binary", options=options("angular"), ld_c=ld)
    radial = lc.LightCurve(lens="binary", options=options("radial"), ld_c=ld)
    records = {}
    for chart, model in (("radial", radial), ("angular", angular), ("radial", radial)):
        # Oppose any process-wide legacy selector. Each explicit curve owns its route.
        for var in ("LCBININT_TEST_RAY_ONLY", "LCBININT_TEST_RAY_VALUE"):
            monkeypatch.setenv(var, "1" if chart == "radial" else "0")
        for grad in (False, True):
            detail = model(TIMES, PARAMS, with_gradient=grad, with_diagnostics=True)
            compact = model(TIMES, PARAMS, with_gradient=grad)
            assert (detail.diagnostics["integrator_backend"] == ["fixed_angle_ray"]) == (chart == "angular")
            np.testing.assert_allclose(compact.magnifications, detail.magnifications, rtol=2e-12)
            if grad:
                np.testing.assert_allclose(compact.gradients, detail.gradients, rtol=1e-8, atol=1e-9)
            records[chart, grad] = compact.magnifications
        np.testing.assert_allclose(lightcurve_magnification(model, TIMES, PARAMS),
                                   records[chart, False], rtol=2e-12)
        np.testing.assert_allclose(lightcurve_value(model, TIMES, PARAMS)["mu"],
                                   records[chart, False], rtol=2e-12)

    default = lc.LightCurve(lens="binary", options=options(None), ld_c=ld)
    for gradient in (False, True):
        result = default(TIMES, PARAMS, with_gradient=gradient, with_diagnostics=True)
        assert result.integrator_backend == ["fixed_angle_ray"]
        np.testing.assert_array_equal(result.magnifications, records["angular", gradient])
        compact = default(TIMES, PARAMS, with_gradient=gradient)
        np.testing.assert_array_equal(compact.magnifications, result.magnifications)
        if gradient:
            np.testing.assert_array_equal(compact.gradients, result.gradients)

    angular.options.binary_integration_chart = "radial"
    np.testing.assert_allclose(angular(TIMES, PARAMS).magnifications, records["radial", False], rtol=2e-12)
    angular.options.binary_integration_chart = None
    assert angular.options.binary_integration_chart is None


@pytest.mark.parametrize("lens,kwargs", [
    ("triple", {}), ("binary", {"jax": True}), ("binary", {"coordinates": "original"}),
    ("binary", {"finite_source_backend": "default"}),
])
def test_reject_incompatible_chart(lens, kwargs):
    with pytest.raises(ValueError, match="binary_integration_chart"):
        lc.LightCurve(lens=lens, options=options("angular", **kwargs))


def test_chart_mutation_and_tracers():
    with pytest.raises(ValueError, match="binary_integration_chart"):
        options("unknown")
    model = lc.LightCurve(lens="binary", options=options("angular"))
    model.options.finite_source_backend = "default"
    with pytest.raises(ValueError, match="binary_integration_chart"):
        model(TIMES, PARAMS)
    model.options.finite_source_backend = "algebraic_boundary"
    jax = pytest.importorskip("jax")
    with pytest.raises(ValueError, match="binary_integration_chart"):
        jax.make_jaxpr(lambda t: model(t, PARAMS).magnifications)(np.array(TIMES))
    with pytest.raises(ValueError, match="binary_integration_chart"):
        jax.make_jaxpr(lambda q: model(np.asarray(TIMES), dict(PARAMS, q=q)).magnifications)(0.1)


@pytest.mark.parametrize("gradient", [False, True])
@pytest.mark.parametrize("times", [[0., .1], np.array([0., .1])])
def test_compact_chart_validates_times_aliases_and_changed_tolerance(gradient, times):
    model = lc.LightCurve(lens="binary", options=options("angular"))
    params = {"t_E": 2., "sep": 1.2, "q": .05, "umin": .4, "rho1": .001}
    model.options.finite_source_reltol = 1.e-5
    compact = model(times, params, with_gradient=gradient)
    detailed = model([0., .1], params, with_gradient=gradient, with_diagnostics=True)
    np.testing.assert_allclose(compact.magnifications, detailed.magnifications)
    np.testing.assert_array_equal(compact.status, detailed.status)
    assert vars(compact).keys() == {field.name for field in fields(lc.LightCurveInfo)}
    assert compact.diagnostics is None
    assert replace(compact, diagnostics={"test": True}).diagnostics == {"test": True}
    if not gradient:
        assert compact.gradients is None and compact.gradient_parameters == ()
    if gradient:
        np.testing.assert_allclose(compact.gradients, detailed.gradients)
    for times, invalid in (([], params), ([np.nan], params), ([0.], dict(params, t_E=0.)),
                           ([0.], dict(params, sep=np.inf)), ([0.], dict(params, rho1=-.01))):
        with pytest.raises(ValueError):
            model(times, invalid, with_gradient=gradient)


def test_compact_parameter_names_preserve_bytes_aliases_and_embedded_nul():
    model = lc.LightCurve(lens="binary", options=options("angular"))
    times = np.asarray(TIMES)
    params = {key.encode(): value for key, value in PARAMS.items()}
    np.testing.assert_array_equal(model(times, params).magnifications,
                                  model(times, PARAMS).magnifications)
    with pytest.raises(KeyError):
        model(times, dict(PARAMS, **{"q\0extra": 1.}))


def caustic_fold(s, q, phase, index):
    """Return the source-plane fold position and its unit normal."""
    masses = np.array([1 / (1 + q), q / (1 + q)])
    lenses = np.array([-s * masses[1], s * masses[0]])
    a, b = (np.poly1d([1., -x]) for x in lenses)
    e = np.exp(1j * phase)
    # On the critical curve, sum(m/(z-lens)^2) = exp(i*phase).
    quartic = (a*b)**2 * complex(e) - b*b * float(masses[0]) - a*a * float(masses[1])
    z = sorted(np.roots(quartic), key=lambda p: (p.real, p.imag))[index]
    offset = z - lenses
    source = z - np.sum(masses / offset.conjugate())
    dz = 1j * e / (-2 * np.sum(masses / offset**3))
    tangent = dz + np.conj(e * dz)
    assert abs(tangent) > 1e-10
    return source, 1j * tangent / abs(tangent)


@pytest.mark.parametrize("ld", [0., .5, 1.])
def test_small_disk_quadrupole_carries_radius_and_lens_derivatives(ld):
    params = dict(s=1.1413567545568002, q=.047859635560571635, rho=.001842147692943382,
                  u0=.04829252397880042, tE=1., t0=0., alpha=0.)
    time = [.43179235927206266]
    model = lc.LightCurve(lens="binary", options=options("angular"), ld_c=ld)
    ref = lc.LightCurve(lens="binary", options=options("radial", finite_source_tol=1e-9,
                                                        finite_source_reltol=1e-9), ld_c=ld)
    candidate = model(time, params, with_gradient=True, with_diagnostics=True)
    strict = ref(time, params, with_gradient=True)
    assert candidate.finite_source_method_name == ["quadrupole"]
    assert candidate.gradient_valid[0] and strict.gradient_valid[0]
    np.testing.assert_allclose(model(time, params).magnifications, candidate.magnifications, rtol=1e-13)
    np.testing.assert_allclose(candidate.magnifications, strict.magnifications, rtol=1e-7)
    np.testing.assert_allclose(candidate.gradients, strict.gradients, rtol=1e-5, atol=1e-6)
    h = params["rho"] * .005
    upper, lower = [model(time, dict(params, rho=params["rho"]+step)).magnifications for step in (h,-h)]
    derivative = candidate.gradients[:, candidate.gradient_parameters.index("rho")]
    np.testing.assert_allclose(derivative, (upper-lower)/(2*h), rtol=1e-5)
    point = model(time, dict(params, rho=0.), with_gradient=True, with_diagnostics=True)
    assert point.finite_source_method_name == ["point_source"]
    assert point.gradients[0, point.gradient_parameters.index("rho")] == 0.


@pytest.mark.parametrize("ld", [0., .53])
def test_hex_flux_convergence_can_require_a_finer_gradient(ld):
    params = dict(t0=6836.420977470508, tE=150.30825112342575, u0=.17655707567737708,
                  s=.9423136828619395, q=.0006162296801569043, rho=.001420900649369163,
                  alpha=np.deg2rad(-78.71366289290629))
    times = [6844.83191, 6844.86411, 6845.465]
    curve = lc.LightCurve(lens="binary", ld_c=ld, options=options("angular"))
    reference = lc.LightCurve(lens="binary", ld_c=ld, options=options(
        "radial", finite_source_tol=1e-9, finite_source_reltol=1e-9))
    scalar = curve(times, params, with_diagnostics=True)
    grad = curve(times, params, with_gradient=True)
    strict = reference(times, params, with_gradient=True)
    assert scalar.finite_source_method_name == ["hexadecapole"] * len(times)
    audited = curve(times, params, with_gradient=True, with_diagnostics=True)
    np.testing.assert_array_equal(grad.gradient_valid, audited.gradient_valid)
    assert np.all(audited.gradient_valid) and np.all(strict.gradient_valid)
    np.testing.assert_allclose(grad.gradients, audited.gradients, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(grad.magnifications, scalar.magnifications, rtol=1e-4)
    assert np.max(np.abs(grad.gradients - strict.gradients) /
                  np.maximum(1., np.abs(strict.gradients))) < 1e-4


def test_close_peak_gradient_check_on_both_sides_of_hex_cutoff():
    # The disk rule accepts four hex derivatives and sends two epochs
    # to angular integration. Check both decisions against scalar fluxes.
    params = dict(s=.45, q=.001, rho=.0003, u0=.001, alpha=.1, tE=10., t0=0.)
    times = 10. * np.linspace(-.01, .01, 161)[[34, 36, 38, 100, 101, 104]]
    model = lc.LightCurve(lens="binary", ld_c=.5, options=options("angular"))
    strict = lc.LightCurve(lens="binary", ld_c=.5, options=options(
        "angular", finite_source_tol=1.e-9, finite_source_reltol=1.e-9))
    result = model(times, params, with_gradient=True, with_diagnostics=True)
    assert result.value_converged.all() and result.gradient_valid.all()
    assert result.finite_source_method_name == [
        "hexadecapole", "hexadecapole", "algebraic_boundary",
        "algebraic_boundary", "hexadecapole", "hexadecapole"]
    scales = dict(t0=.003, tE=10., rho=.0003, q=.001, s=.1, alpha=1., u0=.0003)
    for j, key in enumerate(result.gradient_parameters):
        for step in (1.e-3, 3.e-4):
            h = step * scales[key]

            def at(i):
                value = strict(times, {**params, key: params[key] + i*h})
                assert value.value_converged.all()
                return value.magnifications

            reference = (at(-2) - at(2) + 8*(at(1) - at(-1))) / (12*h)
            error = np.abs(result.gradients[:, j] - reference) / np.maximum(1., np.abs(reference))
            assert np.max(error) < 1.e-4


def test_gradient_check_keeps_accurate_small_disk_hex():
    times = [-.012517378773663247, -.012515227799392828, -.01251307682512241]
    params = dict(s=3.1510731588524283, q=.004535631073712478, rho=2.688717838023867e-5,
                  u0=.0006077892525807354, tE=1., t0=0., alpha=0.)
    model = lc.LightCurve(lens="binary", options=options("angular"))
    reference = lc.LightCurve(lens="binary", options=options(
        "radial", finite_source_tol=1e-8, finite_source_reltol=1e-8))
    result = model(times, params, with_gradient=True, with_diagnostics=True)
    strict = reference(times, params, with_gradient=True)
    assert result.finite_source_method_name == ["hexadecapole"] * len(times)
    assert np.all(result.gradient_valid) and np.all(strict.gradient_valid)
    assert np.max(np.abs(result.gradients - strict.gradients) /
                  np.maximum(1., np.abs(strict.gradients))) < 1e-4


@pytest.mark.parametrize("s,q,phase,index,rho", [
    (1., 1., .6, 0, .003), (.75, .08, 1.3, 1, .001),
    (1.15, .001, .9, 2, 1e-4), (.8, 8., 1.6, 2, .002),
    (.63, 1e-4, 2.1, 2, 5e-5), (1.3, 1., .9, 1, .008),
])
def test_source_limb_grazes_physical_fold(s, q, phase, index, rho):
    fold, normal = caustic_fold(s, q, phase, index)
    angular = options("angular", coordinates="center_of_mass")
    radial = options("radial", coordinates="center_of_mass",
                     finite_source_tol=1e-8, finite_source_reltol=1e-8)
    for ld in (0., .5, 1.):
        reference = lc.LightCurve(lens="binary", ld_c=ld, options=radial)
        curve = lc.LightCurve(lens="binary", ld_c=ld, options=angular)
        for side in (-1, 1):
            for delta in (-.02, -1e-4, -1e-7, 0., 1e-7, 1e-4, .02):
                center = fold + side * rho * (1 + delta) * normal
                epoch = [center.real]
                params = dict(s=s, q=q, rho=rho, u0=center.imag, alpha=0., t0=0., tE=1.)
                ref = reference(epoch, params, with_diagnostics=True)
                for gradient in (False, True):
                    result = curve(epoch, params, with_diagnostics=True, with_gradient=gradient)
                    assert result.value_converged[0] and result.support_certified[0]
                    mu = result.magnifications[0]
                    error = result.diagnostics["error_estimate"][0]
                    assert error <= 1e-4 * max(1., abs(mu))
                    if ref.value_converged[0]:
                        assert abs(mu - ref.magnifications[0]) <= error + ref.diagnostics["error_estimate"][0]
                    if gradient:
                        assert np.all(np.isfinite(result.gradients))
                        if delta == 0.:
                            assert not result.gradient_valid[0]
                        if s == 1. and delta == -.02:
                            # The limb crosses this equal-mass fold transversely.
                            assert result.gradient_valid[0]
                            h = rho * 1e-4
                            offset = np.array([-2., -1., 1., 2.]) * h
                            stencil = curve(center.real + offset, params)
                            assert np.all(stencil.value_converged)
                            # At tE=1 a shift in t0 reverses the epoch shift.
                            dt0 = -np.dot([1., -8., 8., -1.], stencil.magnifications) / (12*h)
                            k = list(result.gradient_parameters).index("t0")
                            np.testing.assert_allclose(result.gradients[0, k], dt0, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("ld", [0., .53])
def test_annual_parallax_u0_gradient_on_shared_trajectory(ld):
    vbm = pytest.importorskip("VBMicrolensing").VBMicrolensing()
    vbm.Tol = vbm.RelTol = 1e-8
    vbm.a1 = ld
    curve = lc.LightCurve(parallax=True, sky=lc.obs.SkyCoord("18:02:29.21", "-28:23:46.5"),
                          t_ref=6842., ld_c=ld, options=options("angular"))
    params = dict(t0=6836.46101, tE=np.exp(5.04286623), u0=.170071017,
                  s=np.exp(-.0550348896), q=np.exp(-7.39280743), alpha=-1.37423167,
                  rho=np.exp(-10.0392104), piEN=.00338621184, piEE=.158991248)
    times = np.array([6800., 6836.4, 6844.83191, 6845.465, 6900.])

    def reference(u0):
        # BinaryMag2 accepts the opposite lens-plane axes. Using the public
        # trajectory holds the ephemeris fixed while comparing the solvers.
        path = curve.source_trajectory(times, dict(params, u0=u0))
        return np.array([vbm.BinaryMag2(params["s"], params["q"], -x, -y, params["rho"])
                         for x, y in zip(path.x, path.y)])

    result = curve(times, params, with_gradient=True)
    assert np.all(result.gradient_valid)
    np.testing.assert_allclose(result.magnifications, reference(params["u0"]), rtol=1e-7)
    h = 1e-6
    derivative = (reference(params["u0"] + h) - reference(params["u0"] - h)) / (2*h)
    np.testing.assert_allclose(result.gradients[:, result.gradient_parameters.index("u0")],
                               derivative, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("ld", [0., .53])
def test_parallax_checks_angular_gradient_in_fitted_coordinates(ld):
    kwargs = dict(parallax=True, sky=lc.obs.SkyCoord("18:02:29.21", "-28:23:46.5"),
                  t_ref=6842., ld_c=ld)
    params = dict(t0=6836.363533166257, tE=np.exp(4.966530435520655), u0=.18680748711931955,
                  q=np.exp(-7.37137255248708), s=np.exp(-.06517385353217062), alpha=-1.3739118012861915,
                  rho=np.exp(-6.467005801289825), piEN=-.010910418040818107, piEE=.1360534031076819)
    times = [6838.52907, 6800., 6838.51426]
    curve = lc.LightCurve(options=options("angular"), **kwargs)
    strict = lc.LightCurve(options=options("radial", finite_source_tol=1e-9,
                                          finite_source_reltol=1e-9), **kwargs)
    a = curve(times, params, with_gradient=True, with_diagnostics=True)
    assert "angular_gradient_within_budget" in a.gradient_stop
    assert np.all(a.gradient_valid)
    np.testing.assert_array_equal(a.gradient_valid, a.diagnostics["gradient_valid"])
    ordinary = curve(times, params, with_gradient=True)
    np.testing.assert_allclose(ordinary.gradients, a.gradients, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(ordinary.magnifications, a.magnifications, rtol=1e-10)
    np.testing.assert_array_equal(ordinary.gradient_valid, a.gradient_valid)
    np.testing.assert_allclose(a.gradients, strict(times, params, with_gradient=True).gradients,
                               rtol=1e-5, atol=1e-5)


def test_parallax_keeps_unverified_caustic_contact_invalid():
    rho = .003
    fold, normal = caustic_fold(1., 1., .6, 0)
    center = fold + rho * normal
    curve = lc.LightCurve(parallax=True, sky=lc.obs.SkyCoord(270., -30.), t_ref=6842.,
                          options=options("angular", coordinates="center_of_mass"))
    params = dict(t0=6842., tE=1., u0=center.imag, alpha=0., s=1., q=1., rho=rho,
                  piEN=0., piEE=0.)
    times = np.array([6842. + center.real])
    a = curve(times, params, with_gradient=True, with_diagnostics=True)
    ordinary = curve(times, params, with_gradient=True)
    assert a.value_converged[0]
    assert not a.gradient_valid[0]
    np.testing.assert_array_equal(ordinary.gradient_valid, a.gradient_valid)
    np.testing.assert_allclose(ordinary.gradients, a.gradients, rtol=1e-8, atol=1e-8)


def test_angular_caustic_vertex_cache_tracks_lens_changes():
    curve = lc.LightCurve(options=options("angular", finite_source_tol=1e-12))
    epoch = [.016830008751774556]
    params = dict(s=3.869196405593219, q=.004582089408815455, rho=3.1430126951461966e-5,
                  t0=0., tE=1., u0=1.7129651189458623e-5, alpha=0.)
    near = curve(epoch, params, with_diagnostics=True)
    assert near.finite_source_method_name == ["algebraic_boundary"]
    assert near.caustic_distances[0] == 0.  # A vertex alone gives only an upper bound.
    assert near.value_converged[0]
    assert near.magnifications[0] == pytest.approx(12910.364228324577, rel=1e-4)
    for key in ("s", "q"):
        changed = dict(params)
        changed[key] *= 1.4
        far = curve(epoch, changed, with_diagnostics=True)
        assert not far.integrator_used[0]
        again = curve(epoch, params, with_diagnostics=True)
        assert again.integrator_used[0]
        np.testing.assert_allclose(again.magnifications, near.magnifications, rtol=1e-10)


# recal2026 geometry 1277. Both embedded angular rules missed the same
# feature and returned 1.905583989 with an estimated error of 9.6e-6.
@pytest.fixture
def narrow_panel():
    p = dict(s=.7296074878696753, q=.09131764263689368, rho=.19705631355871048,
             u0=.5203300547025245, t0=0., tE=1., alpha=0.)
    return np.array([.6355750509428532]), p


def narrow_panel_curve(chart, rtol, ld=.5):
    return lc.LightCurve(lens="binary", ld_c=ld, options=options(
        chart, finite_source_tol=1.e-12, finite_source_reltol=rtol))


def test_linear_limb_narrow_panel_does_not_falsely_converge(narrow_panel):
    t, p = narrow_panel
    angular = narrow_panel_curve("angular", 1.e-5)
    scalar = angular(t, p, with_diagnostics=True)
    gradient = angular(t, p, with_gradient=True)
    radial = narrow_panel_curve("radial", 1.e-7)(t, p)
    assert scalar.value_converged[0] and radial.value_converged[0]
    assert gradient.value_converged[0] and gradient.gradient_valid[0]
    assert abs(scalar[0] - radial[0]) <= scalar.error_estimate[0] + 1.e-7 * radial[0]
    np.testing.assert_allclose([scalar[0], gradient[0]], radial[0], rtol=1.e-6)
    np.testing.assert_allclose(angular(t, p)[0], scalar[0], rtol=1.e-12)

    strict = narrow_panel_curve("angular", 1.e-7)
    for step in (1.e-5, 3.e-6, 1.e-6):
        differences = []
        for key in gradient.gradient_parameters:
            plus = strict(t, {**p, key: p[key] + step})
            minus = strict(t, {**p, key: p[key] - step})
            assert plus.value_converged[0] and minus.value_converged[0]
            differences.append((plus[0] - minus[0]) / (2 * step))
        np.testing.assert_allclose(gradient.gradients[0], differences, rtol=1.e-6, atol=1.e-7)


@pytest.mark.parametrize("ld", [0., .25, .5, .75, 1.])
def test_narrow_panel_neighbourhood(narrow_panel, ld):
    t, p = narrow_panel
    scalar = narrow_panel_curve("angular", 1.e-5, ld)
    strict = narrow_panel_curve("angular", 1.e-7, ld)
    for key in ("time", "u0", "rho"):
        for offset in np.linspace(-.002, .002, 161):
            if offset == 0.:
                continue
            epoch = t + offset if key == "time" else t
            params = p if key == "time" else {**p, key: p[key] + offset}
            value = scalar(epoch, params)
            # The tangents force extra angular refinement around the peak.
            reference = strict(epoch, params, with_gradient=True)
            assert value.value_converged[0] and reference.value_converged[0]
            assert value[0] == pytest.approx(reference[0], rel=1.e-5), (key, offset)


@pytest.mark.parametrize("ld", [0., .5])
def test_resolved_fold_neighbor_and_exact_contact(ld):
    # Offsets from the same fold at critical phase 0.74. The heavier
    # member is on the positive x axis in the VBM frame.
    rho = .005
    near = complex(.06677785586614446, .005265722355440872)
    normal = 1j * np.exp(-.37j)
    contact = near + 1.e-5 * rho * normal
    curve = lc.LightCurve(ld_c=ld, options=options("angular"))
    p = dict(s=1., q=.1, t0=0., tE=1., u0=near.imag, alpha=0., rho=rho)
    result = curve([near.real], p, with_gradient=True, with_diagnostics=True)
    assert result.value_converged[0] and result.gradient_valid[0]
    assert result.support_certified[0]
    tangent = curve([contact.real], dict(p, u0=contact.imag), with_gradient=True)
    assert tangent.value_converged[0] and not tangent.gradient_valid[0]
    again = curve([near.real], p, with_gradient=True)
    assert again.gradient_valid[0]
    np.testing.assert_allclose(again.gradients, result.gradients, rtol=1.e-8, atol=1.e-8)


def test_uniform_gradient_retry_matches_scalar_mass_difference():
    p = dict(s=.95, q=.01, rho=.005, t0=0., tE=10., u0=.03, alpha=.5)
    times = [-.75, -.7425]
    result = lc.LightCurve(options=options("angular"))(times, p, with_gradient=True)
    assert result.value_converged.all() and result.gradient_valid.all()
    strict = lc.LightCurve(options=options(
        "angular", finite_source_tol=1.e-9, finite_source_reltol=1.e-9))
    h = 1.e-7
    plus, minus = [strict(times, dict(p, q=p["q"]+sign*h)) for sign in (1, -1)]
    assert plus.value_converged.all() and minus.value_converged.all()
    derivative = (plus.magnifications - minus.magnifications) / (2*h)
    np.testing.assert_allclose(result.gradients[:, result.gradient_parameters.index("q")],
                               derivative, rtol=1.e-4, atol=1.e-4)
