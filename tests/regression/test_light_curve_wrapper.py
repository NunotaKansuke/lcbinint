import numpy as np
import pytest


def test_parameters_accept_keyword_overrides_and_geometry_helpers():
    lcbinint = pytest.importorskip("lcbinint")
    params = lcbinint.Parameters(t0=0.0, tE=1.0, u0=0.2, s=1.1, q=0.2, rho=0.0)
    curve = lcbinint.LightCurve()

    overridden = curve([0.0], params, u0=0.8)
    expected = curve([0.0], {"t0": 0.0, "tE": 1.0, "u0": 0.8, "s": 1.1, "q": 0.2, "rho": 0.0})
    assert np.allclose(overridden, expected)

    trajectory = curve.source_trajectory([0.0], params)
    assert trajectory.times == [0.0]
    assert len(trajectory.x) == 1
    assert curve.separation(params) == pytest.approx(1.1)


def test_model_parallax_false_disables_option_flag():
    lcbinint = pytest.importorskip("lcbinint")
    sky = lcbinint.obs.SkyCoord(270.0, -30.0)
    model = lcbinint.Model(parallax=False, sky=sky, t_ref=2459000.0)
    options = lcbinint.Options()
    options.parallax_mode = 1
    curve = lcbinint.LightCurve(options=options, model=model)
    baseline = lcbinint.LightCurve(model=model)
    params = dict(
        t0=2459000.0, tE=20.0, u0=0.1, s=1.1, q=0.2, rho=0.0,
        piEN=0.1, piEE=0.05, ra=270.0, dec=-30.0,
    )

    assert np.allclose(curve([2459020.0], params), baseline([2459020.0], params))


def test_single_source_value_buffers_preserve_time_array_inputs():
    lcbinint = pytest.importorskip("lcbinint")
    curve = lcbinint.LightCurve()
    params = dict(t0=0.0, tE=1.0, u0=0.2, s=1.1, q=0.2, rho=0.0)
    unaligned = np.ndarray((3,), dtype=np.float64, buffer=bytearray(25), offset=1)
    unaligned[:] = [0.1, 0.2, 0.3]
    for times in (0.1, [], [0.1], np.arange(6.0)[::-2],
                  unaligned, np.asarray([0.1, 0.2], dtype=">f8")):
        actual = curve.magnification(times, params)
        expected = curve._native.magnification(
            np.ascontiguousarray(times, dtype=np.float64), params
        )
        np.testing.assert_array_equal(actual, expected)
    with pytest.raises(ValueError, match="one-dimensional"):
        curve.magnification([[0.1]], params)


@pytest.mark.parametrize("time,u0,s,q,rho,reference", [
    (-1.905843460588628, -0.01742508351026438, 2.3418826235805925,
     0.002883404936862509, 0.003739403643682719, 3.5246466408287764),
    (-0.13659909760811498, -0.317858318820272, 0.6644975030611072,
     0.020117127126223933, 0.9509862925080927, 2.3836041107483363),
])
def test_auto_recovers_unresolved_cartesian_images(time, u0, s, q, rho, reference):
    # Six-panel verification references for a small disk and a caustic
    # engulfed by a large disk. The first Cartesian chart can exhaust itself.
    lcbinint = pytest.importorskip("lcbinint")
    curve = lcbinint.LightCurve(options=lcbinint.Options(nbin="auto", reltol=1e-3),
                                limb_darkening=lcbinint.LimbDarkening.linear(0.5))
    params = dict(t0=0., tE=1., alpha=0., u0=u0, s=s, q=q, rho=rho)
    assert curve.magnification([time], params)[0] == pytest.approx(reference, rel=1e-3)
