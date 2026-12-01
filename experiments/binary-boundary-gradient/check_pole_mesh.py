"""Run the binary uniform experiment and a step-halved finite-difference check."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True, type=Path,
                        help="Directory containing the built lcbinint package")
    args = parser.parse_args()
    package = args.package.resolve()
    os.environ["LCBININT_TEST_POLE_MESH"] = "1"
    sys.meta_path[:] = [f for f in sys.meta_path if "editable" not in str(f)]
    sys.path.insert(0, str(package))
    import lcbinint as lc

    assert Path(lc._native.__file__).resolve().is_relative_to(package)

    def curve(tol):
        return lc.LightCurve(lens="binary", options=lc.Options(
            coordinates="vbm", finite_source_backend="algebraic_boundary",
            finite_source_tol=tol, finite_source_reltol=tol))

    # Case 360, followed by a nearby geometry where accuracy is still limited.
    for radius_factor in (1., 1.03):
        p = dict(s=.8128172312067551, q=.002452972911891556,
                 rho=.5183622785278365 * radius_factor, u0=-.15986627100973821,
                 t0=0., tE=1., alpha=0.)
        t = np.array([-.009284599891722117 - .08 * p["rho"]])
        result = curve(1e-4)(t, p, with_gradient=True, with_diagnostics=True)
        jac = result.gradients[0]
        tight = curve(1e-8)
        errors = []
        stability = []
        for axis, key in enumerate(result.gradient_parameters):
            h = 1e-4 * min(p["rho"], abs(p[key]) or p["rho"])
            fd = []
            for step in (h, h/2):
                a = tight(t, {**p, key: p[key]+step}).magnifications[0]
                b = tight(t, {**p, key: p[key]-step}).magnifications[0]
                fd.append((a-b)/(2*step))
            errors.append(abs(jac[axis]-fd[-1])/max(1., abs(fd[-1])))
            stability.append(abs(fd[1]-fd[0])/max(1., abs(fd[1])))
        count = result.diagnostics["node_evaluations"][0]
        print(f"rho factor {radius_factor:.2f}, evaluations {count}, "
              f"scaled gradient error {max(errors):.3g}, "
              f"FD half-step change {max(stability):.3g}")
        assert np.isfinite(jac).all()
        if radius_factor == 1.:
            assert max(errors) < 1e-6
            # Distinguishes the experimental 31-point wide panel from stable replay.
            assert count < 150
        else:
            # A repaired parent supplies near-real roots to its new subspans.
            assert max(errors) < 1e-5


if __name__ == "__main__":
    main()
