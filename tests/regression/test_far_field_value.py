"""The scalar unit approximation has a disk-wide error budget."""
import numpy as np
import pytest
import lcbinint as lc


@pytest.mark.parametrize("kind", ["binary", "circular", "triple"])
@pytest.mark.parametrize("limb", [0., .5])
def test_far_field_respects_tolerance_and_preserves_tangents(kind, limb):
    p = dict(s=1.2, q=.2, t0=0., tE=2., rho=.003, u0=.15, alpha=.4)
    settings = dict(lens="binary", ld_c=limb)
    if kind == "triple":
        settings["lens"] = "triple"
        p.update(q2=.1, sep2=.8, ang=1.2)
    if kind == "circular":
        pytest.importorskip("jax").config.update("jax_enable_x64", True)
        settings.update(orbital_motion="circular", t_ref=0.)
        p.update(g1=.03, g2=-.02, g3=.01)

    def model(tol):
        return lc.LightCurve(**settings, options=lc.Options(
            coordinates="vbm", finite_source_tol=tol, finite_source_reltol=0.))

    times = np.array([25., 0., -25.])
    loose = model(1e-3)
    out = loose.info(times, p)
    tight = model(1e-8)(times, p)
    idx = [0, 2]
    assert list(np.asarray(out.diagnostics["stop"])[idx]) == ["far_field_unit_bound"] * 2
    assert out.diagnostics["stop"][1] != "far_field_unit_bound"
    np.testing.assert_array_equal(loose(times, p).magnifications[idx], [1., 1.])
    err = out.diagnostics["error_estimate"][idx]
    excess = tight.magnifications[idx] - 1.
    assert np.all((0 < excess) & (excess <= err) & (err <= 1e-3))
    joint = loose(times, p, with_gradient=True)
    assert np.all(joint.magnifications[idx] > 1.)
    assert np.all(np.abs(joint.gradients[idx, joint.gradient_parameters.index("t0")]) > 0.)

    # Differentiate the tighter scalar model, which resolves the wing excess.
    # This checks the public parameter pullback, including orbital motion.
    wing_times = times[idx]
    detailed = loose.info(wing_times, p, with_gradient=True)
    assert list(detailed.diagnostics["stop"]) == ["far_field_quadrupole"] * 2
    np.testing.assert_allclose(joint.gradients[idx], detailed.gradients, rtol=1e-10, atol=1e-14)
    reference = model(1e-9)
    for column, name in enumerate(joint.gradient_parameters):
        if name not in p:
            continue
        h = 2e-4 * max(1., abs(p[name]))
        plus = reference(wing_times, {**p, name: p[name] + h}).magnifications
        minus = reference(wing_times, {**p, name: p[name] - h}).magnifications
        np.testing.assert_allclose(joint.gradients[idx, column], (plus - minus) / (2 * h),
                                   rtol=2e-3, atol=5e-10, err_msg=name)
