"""Regression cases for uniform and linear-limb binary angular slicing."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    args = parser.parse_args()
    package = args.package.resolve()
    sys.meta_path[:] = [f for f in sys.meta_path if "editable" not in str(f)]
    sys.path.insert(0, str(package))
    import lcbinint as lc

    assert Path(lc._native.__file__).resolve().is_relative_to(package)
    # s, q, rho, source x and y in the test-bank convention.
    cases = {
        360: (.8128172312067551, .002452972911891556, .5183622785278365,
              .009284599891722117, .15986627100973821),
        591: (1.33785708142373, .0017331749457546901, .006214131317739754,
              .0013811974826944138, -.0023799450974961124),
        429: (.8825260517021432, .0008788373269010176, .00029821630033484864,
              .0006637577238134693, .0010693888754377899),
        1235: (.4907165561511101, .2765108317331833, .31787435464773617,
               .7748582157058994, -1.6160799712660912),
        3591: (1., .011802527264107573, .18357189278323174,
               .20147386563136852, .41018548244638164),
        2176: (.24957021540374721, .12402793754785084, .0001398780067646137,
               .0015087530382331578, .00987431088672335),
        3267: (.5827883844341736, .001639262172408362, 4.6720061710899364e-5,
               -.0002470489125000289, .000919499004957555),
        # The heavy-origin ray develops 0, 2, 4, 2, 0 crossings within
        # 0.013 rad. Missing the inner pair moves the flux by up to 17%.
        7021: (1., .013412572691255044, .00467255041951023,
               .00297155870790998, -.16058174916205362),
        223: (.38743680855086243, .0041232246473781355, .00025200188553481807,
              .0007540744143219927, -.00003423034874134318),
    }

    s, q, rho, x, y = cases[360]
    cases["360 reciprocal q"] = (s, 1/q, rho, x, y)
    s, q, rho, x, y = cases[7021]
    cases["7021 larger disk"] = (s, q, 1.1*rho, x, y)
    cases["7021 lower q"] = (s, .95*q, rho, x, y)

    def evaluate(times, params, gradient, ld=0., tol=1e-4):
        curve = lc.LightCurve(lens="binary", ld_c=ld, options=lc.Options(
            coordinates="vbm", finite_source_backend="algebraic_boundary",
            finite_source_tol=tol, finite_source_reltol=tol))
        return curve(times, params, with_gradient=gradient, with_diagnostics=True)

    for key, (s, q, rho, x, y) in cases.items():
        params = dict(s=s, q=q, u0=-y, rho=rho, t0=0., tE=1., alpha=0.)
        times = -x + rho*np.array([-.08, 0., .08])
        os.environ.pop("LCBININT_TEST_RAY_TOL", None)
        os.environ.pop("LCBININT_TEST_RAY_ONLY", None)
        os.environ.pop("LCBININT_TEST_RAY_VALUE", None)
        stable = evaluate(times, params, True)
        os.environ["LCBININT_TEST_RAY_TOL"] = "1e-6"
        os.environ["LCBININT_TEST_RAY_ONLY"] = "1"
        ray = evaluate(times, params, True)
        for stop in ray.diagnostics["stop"]:
            assert stop.startswith("experimental_angular_ray"), (key, stop)
        assert np.all(ray.support_certified) and np.all(ray.value_converged)
        assert all(s=="fixed_angle_ray" for s in ray.diagnostics["integrator_backend"])
        assert np.all(ray.diagnostics["error_estimate"] <= 1e-4*np.maximum(1.,ray.magnifications))
        np.testing.assert_allclose(ray.magnifications, stable.magnifications, rtol=1e-4)
        os.environ["LCBININT_TEST_RAY_VALUE"] = "1"
        scalar = evaluate(times, params, False)
        assert all(s.startswith("experimental_angular_ray") for s in scalar.diagnostics["stop"])
        assert np.all(scalar.support_certified) and np.all(scalar.value_converged)
        assert all(s=="fixed_angle_ray" for s in scalar.diagnostics["integrator_backend"])
        np.testing.assert_allclose(scalar.magnifications, ray.magnifications, rtol=2e-6)
        del os.environ["LCBININT_TEST_RAY_VALUE"]
        reference = stable
        if key in (7021, "7021 larger disk", "7021 lower q"):
            os.environ["LCBININT_TEST_RAY_ONLY"] = "exact"
            exact = evaluate(times, params, True)
            assert all("exact_projection" in stop for stop in exact.diagnostics["stop"])
            np.testing.assert_allclose(ray.magnifications, exact.magnifications, rtol=1e-5)
            np.testing.assert_allclose(ray.gradients, exact.gradients, rtol=1e-5, atol=1e-5)
            os.environ["LCBININT_TEST_RAY_ONLY"] = "1"
            if key == "7021 lower q":
                # The radial rho derivative differs from cold differences by
                # 1.9e-4 at the last epoch. Test rho independently below.
                reference = exact
        delta = np.max(abs(ray.gradients-reference.gradients)/np.maximum(1., abs(reference.gradients)))
        print(f"case {key}, maximum scaled gradient difference {delta:.3g}")
        assert delta < 1e-4
        # One difficult independent direction per geometry. Thin-source
        # differences at very small steps are limited by primal roundoff.
        axis = {360: "q", 3591: "q", "360 reciprocal q": "q", 223: "t0", 429: "s",
                1235: "s", "7021 lower q": "rho"}.get(key, "u0")
        i = ray.gradient_parameters.index(axis)
        h = 1e-4*min(rho, abs(params[axis]) or rho)
        fd = []
        for step in (h, h/2):
            plus = evaluate(times, {**params, axis: params[axis]+step}, False, tol=1e-8)
            minus = evaluate(times, {**params, axis: params[axis]-step}, False, tol=1e-8)
            fd.append((plus.magnifications-minus.magnifications)/(2*step))
        uncertainty = abs(fd[0]-fd[1])
        assert np.all(abs(ray.gradients[:, i]-fd[1]) <=
                      4*uncertainty + 5e-5*np.maximum(1., abs(fd[1])))

    # The public value/gradient routes share the linear brightness law.
    os.environ.pop("LCBININT_TEST_RAY_TOL")
    os.environ.pop("LCBININT_TEST_RAY_ONLY")
    ld = evaluate(times, params, True, ld=.5)
    value = evaluate(times, params, False)
    os.environ["LCBININT_TEST_RAY_TOL"] = "1e-6"
    os.environ["LCBININT_TEST_RAY_ONLY"] = "1"
    ld_angle = evaluate(times, params, True, ld=.5)
    assert all("linear_limb" in stop for stop in ld_angle.diagnostics["stop"])
    np.testing.assert_allclose(ld_angle.magnifications, ld.magnifications, rtol=1e-4)
    np.testing.assert_allclose(ld_angle.gradients, ld.gradients, rtol=3e-4, atol=1e-4)
    np.testing.assert_array_equal(evaluate(times, params, False).magnifications, value.magnifications)
    os.environ["LCBININT_TEST_RAY_VALUE"] = "1"
    ld_scalar = evaluate(times, params, False, ld=.5)
    del os.environ["LCBININT_TEST_RAY_VALUE"]
    assert all("linear_limb" in stop for stop in ld_scalar.diagnostics["stop"])
    np.testing.assert_allclose(ld_scalar.magnifications, ld_angle.magnifications, rtol=2e-6)

    # Specifying the angular tolerance alone selects the same strict route.
    # Ask for unattainable quadrature precision to exercise the failure path.
    del os.environ["LCBININT_TEST_RAY_ONLY"]
    os.environ["LCBININT_TEST_RAY_TOL"] = "1e-30"
    s, q, rho, x, y = cases[360]
    p = dict(s=s, q=q, rho=rho, u0=-y, alpha=0., t0=0., tE=1.)
    try:
        evaluate([-x], p, True)
    except RuntimeError as exc:
        assert "angular-only integration failed" in str(exc), str(exc)
    else:
        raise AssertionError("expected exhaustion of the angular quadrature")

    os.environ["LCBININT_TEST_RAY_VALUE"] = "1"
    try:
        evaluate([-x], p, False)
    except RuntimeError as exc:
        assert "angular-only integration failed" in str(exc), str(exc)
    else:
        raise AssertionError("expected exhaustion of the scalar angular quadrature")

    # Reusing a model at the same epoch must respect the current selector.
    model = lc.LightCurve(lens="binary", options=lc.Options(
        coordinates="vbm", finite_source_backend="algebraic_boundary",
        finite_source_tol=1e-4, finite_source_reltol=1e-4))
    del os.environ["LCBININT_TEST_RAY_TOL"], os.environ["LCBININT_TEST_RAY_VALUE"]
    ordinary = model([-x], p, with_diagnostics=True)
    os.environ["LCBININT_TEST_RAY_VALUE"] = "exact"
    angular = model([-x], p, with_diagnostics=True)
    assert "exact_projection" in angular.diagnostics["stop"][0]
    np.testing.assert_allclose(ordinary.magnifications, angular.magnifications, rtol=1e-4)
    del os.environ["LCBININT_TEST_RAY_VALUE"]
    restored = model([-x], p, with_diagnostics=True)
    np.testing.assert_array_equal(ordinary.magnifications, restored.magnifications)
    assert list(restored.diagnostics["stop"]) == list(ordinary.diagnostics["stop"])

    # Put the source limb directly on a planetary caustic fold. The central
    # value is continuous, but a two-sided derivative need not exist here.
    p=dict(s=1.15,q=.001,rho=1e-4,t0=0.,tE=1.,alpha=0.,u0=-.0164909069744668)
    t=[.26020500325652623]
    for coef in (0.,.5,1.):
        def model_at(chart,tol):
            return lc.LightCurve(lens="binary",ld_c=coef,options=lc.Options(
                coordinates="center_of_mass",finite_source_backend="algebraic_boundary",
                binary_integration_chart=chart,finite_source_tol=tol,finite_source_reltol=tol))
        reference=model_at("radial",1e-8)(t,p,with_diagnostics=True)
        angle=model_at("angular",1e-4)
        for gradient in (False,True):
            fitted=angle(t,p,with_gradient=gradient,with_diagnostics=True)
            assert fitted.value_converged[0] and fitted.support_certified[0]
            assert fitted.diagnostics["integrator_backend"]==["fixed_angle_ray"]
            error=fitted.diagnostics["error_estimate"][0]
            assert abs(reference.magnifications[0]-fitted.magnifications[0]) <= (
                error+reference.diagnostics["error_estimate"][0])
            if gradient:
                assert not fitted.gradient_valid[0]

    # Two polar origins resolve the same narrow brightness feature to very
    # different accuracy even with exact projected contacts.
    near_fold = {**p, "u0": -.01649090698347127}
    epoch = [.2602050032521766]
    def near_fold_value(chart, tolerance):
        options = lc.Options(coordinates="center_of_mass",
                             finite_source_backend="algebraic_boundary",
                             binary_integration_chart=chart,
                             finite_source_tol=tolerance, finite_source_reltol=tolerance)
        return lc.LightCurve(lens="binary", ld_c=.5, options=options)(
            epoch, near_fold, with_diagnostics=True)
    reference = near_fold_value("radial", 1e-8)
    os.environ["LCBININT_TEST_RAY_VALUE"] = "exact"
    try:
        exact = near_fold_value(None, 1e-4)
    finally:
        del os.environ["LCBININT_TEST_RAY_VALUE"]
    assert reference.value_converged[0] and exact.value_converged[0]
    assert "exact_projection" in exact.diagnostics["stop"][0]
    assert abs(exact.magnifications[0] - reference.magnifications[0]) <= (
        exact.diagnostics["error_estimate"][0] + reference.diagnostics["error_estimate"][0])

if __name__ == "__main__":
    main()
