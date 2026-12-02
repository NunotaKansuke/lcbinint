import lcbinint as lc
import pytest


@pytest.mark.parametrize("relative", [False, True])
def test_triple_uniform_angular_refines_to_requested_accuracy(relative):
    params = dict(t0=-0.6150927267394029, u0=-1.7361284814339581, tE=1.,
                  alpha=1.1243975452882156, s=0.4230440038855485,
                  q=0.003405898320682317, q2=0.05993340385792123,
                  sep2=0.9206972559277807, ang=-1.9025446049478152, rho=.03)
    # Source-angle Green integral with 60-digit arithmetic, case 1175.
    reference = 1.21410779589505007796
    counts = []
    for tol in (1e-5, 1e-9):
        atol, rtol = (0., tol) if relative else (tol, 0.)
        model = lc.LightCurve(lens="triple", options=lc.Options(
            coordinates="vbm", finite_source_tol=atol, finite_source_reltol=rtol))
        result = model.info([0.], params)
        assert result.value_converged[0]
        assert result.diagnostics["stop"][0] == "triple_uniform_angular"
        value = result.magnifications[0]
        assert model([0.], params).magnifications[0] == value
        assert abs(value - reference) <= atol + rtol * reference
        assert 0 < result.diagnostics["error_estimate"][0] <= atol + rtol * value
        counts.append(result.diagnostics["node_evaluations"][0])
    assert counts[1] > counts[0]


def test_limb_disk_enclosure_for_small_source():
    params = dict(t0=0., u0=.1, tE=1., alpha=1.588061056151619, s=1.,
                  q=1e-8, q2=1e-7, sep2=1.000001, ang=1.0471975511965976,
                  rho=1e-5)
    model = lc.LightCurve(lens="triple", ld_c=.5, options=lc.Options(
        coordinates="vbm", finite_source_tol=.001, finite_source_reltol=.001))
    result = model.info([-1., -.2, 0.], params)
    assert result.value_converged.all()
    # Independent VBMicrolensing 5.5 reference with both tolerances at 1e-8.
    for i, reference in enumerate((1.3380950068583868, 4.5555750276750135)):
        assert result.diagnostics["stop"][i] == "triple_bounded_limb_disk"
        error = result.diagnostics["error_estimate"][i]
        assert abs(result.magnifications[i] - reference) < error
        assert error <= .001 * (1 + result.magnifications[i])


@pytest.mark.parametrize("case,atol,rtol", [
    (639, 1e-3, 1e-3), (639, 0., 1e-3), (639, 1e-3, 0.), (1370, 1e-3, 1e-3),
])
def test_uniform_contact_with_changing_image_count(case, atol, rtol):
    # Case 639 has four or six images along the source limb.
    params = dict(t0=1.4686505463178054, u0=.988748176758691, tE=1.,
                  alpha=2.8847231048426503, s=2.6616303490303435,
                  q=.006826588460331341, q2=.0002569741354577407,
                  sep2=.44935047569187386, ang=-.8190328459863387, rho=.001)
    reference_mu = 1.487619149964299
    if case == 1370:
        # A caustic-centred source with two low-mass companions exercises
        # repeated refinement of the chord carrying the shape derivative.
        params = dict(t0=.11760939598524082, u0=-.0616102478588743, tE=1.,
                      alpha=-2.3017109781284146, s=1.9982415275937482,
                      q=.0003050878794266921, q2=.0003485681750324007,
                      sep2=.9369862879664976, ang=1.5467907575708821, rho=.001)
        reference_mu = 10.124663316249759
    model = lc.LightCurve(lens="triple", options=lc.Options(
        coordinates="vbm", finite_source_tol=atol, finite_source_reltol=rtol))
    value = model([0.], params)
    info = model.info([0.], params)
    assert value.value_converged[0] and info.value_converged[0]
    assert info.diagnostics["stop"][0] == "triple_uniform_polar_contact"
    mu = value.magnifications[0]
    assert info.magnifications[0] == mu
    error = info.diagnostics["error_estimate"][0]
    assert abs(mu - reference_mu) <= error <= atol + rtol * mu

    if atol > 0 and rtol > 0:
        joint = model.info([0.], params, with_gradient=True)
        assert joint.diagnostics["stop"][0] == info.diagnostics["stop"][0]
        assert joint.gradient_valid[0] and joint.value_converged[0]
        assert abs(joint.magnifications[0] - reference_mu) <= joint.diagnostics["error_estimate"][0]
        # Use a separate tighter value mesh for the FD across this caustic.
        reference = lc.LightCurve(lens="triple", options=lc.Options(
            coordinates="vbm", finite_source_tol=1e-7, finite_source_reltol=1e-7))
        step = 1e-8
        for name, derivative in zip(joint.gradient_parameters, joint.gradients[0]):
            plus = reference([0.], dict(params, **{name: params[name]+step}))
            minus = reference([0.], dict(params, **{name: params[name]-step}))
            assert plus.value_converged[0] and minus.value_converged[0]
            fd = (plus.magnifications[0]-minus.magnifications[0]) / (2*step)
            assert derivative == pytest.approx(fd, rel=5e-4, abs=1e-4)


@pytest.mark.parametrize("limb,epoch,reason", [
    (0., 0., "triple_uniform_angular"),
    (.5, -.2, "triple_bounded_limb_disk"),
    (.5, 0., "triple_bounded_limb_disk"),
])
def test_joint_integral_gradient_matches_public_value(limb, epoch, reason):
    if limb == 0.:
        params = dict(t0=-.6150927267394029, u0=-1.7361284814339581, tE=1.,
                      alpha=1.1243975452882156, s=.4230440038855485,
                      q=.003405898320682317, q2=.05993340385792123,
                      sep2=.9206972559277807, ang=-1.9025446049478152, rho=.03)
    else:
        params = dict(t0=0., u0=.1, tE=1., alpha=1.588061056151619, s=1.,
                      q=1e-8, q2=1e-7, sep2=1.000001, ang=1.0471975511965976,
                      rho=1e-5)
    model = lc.LightCurve(lens="triple", ld_c=limb, options=lc.Options(
        coordinates="vbm", point_source_threshold=1e12, hexadecapole_threshold=1e12,
        finite_source_tol=.001, finite_source_reltol=.001))
    value = model.info([epoch], params)
    joint = model.info([epoch], params, with_gradient=True)
    assert value.diagnostics["stop"][0] == joint.diagnostics["stop"][0] == reason
    assert joint.value_converged[0] and joint.gradient_valid[0]
    assert joint.magnifications[0] == pytest.approx(value.magnifications[0], abs=1e-7)
    for name, derivative in zip(joint.gradient_parameters, joint.gradients[0]):
        step = 1e-6
        if name in ("rho", "q", "q2"):
            step = min(step, .25 * params[name])
        plus = model([epoch], dict(params, **{name: params[name]+step})).magnifications[0]
        minus = model([epoch], dict(params, **{name: params[name]-step})).magnifications[0]
        assert derivative == pytest.approx((plus-minus)/(2*step), rel=1e-4, abs=1e-5)
