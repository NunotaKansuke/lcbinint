"""Compare native contact angles and per-sector crossings with exact rational counts.

Pass the compiled check_projection_contacts.cpp executable. The reporter gets
no center-image witnesses or radial-solver results. Case 7021 exercises both
polar origins because their angular crossing patterns are different.
The default also compares certified projective boxes and their sector counts
against independent rational intervals. Use --boxes-only to run that group.
"""
import argparse
from bisect import bisect_right
import json
import math
import subprocess
from pathlib import Path

from angular_event_reference import projection_cuts


CASES = {
    360: (.8128172312067551, .002452972911891556, .5183622785278365,
          .009284599891722117, .15986627100973821),
    429: (.8825260517021432, .0008788373269010176, .00029821630033484864,
          .0006637577238134693, .0010693888754377899),
    3267: (.5827883844341736, .001639262172408362, 4.6720061710899364e-05,
           -.0002470489125000289, .000919499004957555),
    7021: (1., .013412572691255044, .00467255041951023,
           .00297155870790998, -.16058174916205362),
}


def configurations(case, s, q, rho, x, y):
    offsets = [(0., 0., 1.)]
    if case != 429:
        offsets += [(-.08, 0., 1.), (.08, 0., 1.)]
    if case in (360, 3267):
        offsets += [(0., -.4, .8), (0., .4, 1.2)]
    for dx, dy, rs in offsets:
        cx, cy = x+rho*dx, y+rho*dy
        yield dx, dy, rs, 'heavy', (s, 1/q, rho*rs, cx, cy)
        if case == 7021:
            yield dx, dy, rs, 'light', (s, q, rho*rs, -cx, -cy)


def compare_contacts(tokens, exact, expected_counts):
    if "error" in tokens:
        return {"failure": " ".join(tokens[tokens.index("error")+1:])}, False
    split = tokens.index("intervals")
    native = list(map(float, tokens[:split:2]))
    resolved = list(map(int, tokens[1:split:2]))
    midpoints = list(map(float, tokens[split+1::2]))
    counts = list(map(int, tokens[split+2::2]))
    sector = [bisect_right(exact, angle) for angle in midpoints]
    counts_match = (len(midpoints)==len(exact)+1 and
        counts==[expected_counts[i] for i in sector] and
        (not exact or len({i%len(exact) for i in sector})==len(exact)))
    edges = [0., *exact, 2*math.pi]
    spacing = min(b-a for a, b in zip(edges, edges[1:]))
    result = dict(native=len(native), min_gap=spacing,
                  unresolved=resolved.count(0), counts_match=counts_match)
    if len(native)!=len(exact):
        return result, False
    delta = max((abs(a-b) for a, b in zip(native, exact)), default=0.)
    result["max_angle_error"] = delta
    return result, all(resolved) and counts_match and delta<=min(1.e-8,spacing/10)


def certificate_cases():
    yield "ordinary", (1.2, .35, .06, .3, .1)
    for case in CASES:
        for dx, dy, _, origin, params in configurations(case, *CASES[case]):
            if dx==dy==0.:
                yield f"{case}-{origin}", params
    # At z=(1/2,±1/2) the source limb is tangent to the image of the
    # slope ±1 ray. The contact falls exactly on the Bernstein chart seam.
    for y in (-1., 1.):
        yield f"seam{y:+.0f}", (.5, 1., .125, -.125, y)


def check_certificates(reporter):
    failures = 0
    for case, params in certificate_cases():
        data = " ".join(map(repr, params))+"\n"
        reference = None
        for mode in ("--narrow", "--wide"):
            tokens = subprocess.check_output([reporter, mode], input=data, text=True).split()
            m, X, Y = map(float, tokens[:3])
            if reference is None:
                reference = projection_cuts(params[0], m, X, Y, params[2], with_directions=True)
            exact, counts, directions = reference
            seam = case.startswith("seam")
            unresolved = tokens[3:] == ["inconclusive"]
            result = dict(case=case, mode=mode, expected_directions=len(directions),
                          inconclusive=unresolved)
            if seam:
                # The two independent charts test both signs of unit slope.
                expected = -math.copysign(math.pi/4, Y)
                success = (expected, expected) in directions and unresolved
            elif unresolved:
                # The lower precision filter can decline tight clusters.
                # The ordinary case must be certified in either precision.
                success = mode=="--narrow" and case!="ordinary"
            elif "contacts" in tokens and "boxes" in tokens:
                end = tokens.index("contacts")
                fields = list(map(float, tokens[4:end]))
                boxes = list(zip(fields[::3], fields[1::3], fields[2::3]))
                # Both lists use [-pi/4,3pi/4). Ordering and disjointness
                # plus strict one-to-one containment prove complete coverage.
                ordered = (all(a[2]<=b[0] for a,b in zip(boxes,boxes[1:])) and
                           all(-math.pi/4<=lo<seed<hi<=3*math.pi/4 for lo,seed,hi in boxes))
                # Leave room for rounding SymPy's two rational endpoints
                # to angles. Each entire oracle interval must be inside.
                margin = 8*math.ulp(math.pi)
                covered = (len(fields)==3*len(directions) and ordered and
                           all(lo+margin<left<=right<hi-margin
                               for (lo,_,hi),(left,right) in zip(boxes,directions)))
                details, sectors_ok = compare_contacts(tokens[end+1:], exact, counts)
                result.update(details, covered=covered)
                success = covered and sectors_ok
                if case=="3267-heavy":
                    # Exercise narrow isolated directions in both charts.
                    gap = min(b[1]-a[0] for a,b in zip(directions, directions[1:]))
                    success &= gap<1.e-6 and directions[0][1]<math.pi/4<directions[-1][0]
                    result["min_projective_gap"] = gap
            else:
                result["failure"] = " ".join(tokens[3:])
                success = False
            result["pass"] = success
            print(json.dumps(result), flush=True)
            failures += not success
    return failures


def check_errors(reporter):
    import sympy as sp
    # Case 225 has substantial cancellation between the radial endpoints
    # in the derivative normal to the binary axis. Case 6673 probes the
    # same accounting and the inner radial quadrature on a small LD disk.
    inputs = [
        ("cancellation", (3.3680622790048678, 1./.026621150520302686, 3.4335399077974994e-5,
                          -2.992335894494275, .024604973909008034, 0.)),
        ("small-ld", (.41270856575091047, 1./.0009681368609995699, .000503016527276904,
                      -.0006114278689546195, .0010173543792243967, .5)),
    ]
    failures = 0
    for case, params in inputs:
        report = subprocess.check_output([reporter, "--errors"], text=True,
                                         input=" ".join(map(repr, params))+"\n").split()
        success = report[3:] == ["checked"]
        print(json.dumps(dict(case=case, result=report[3:], passed=success)), flush=True)
        failures += not success
    # At high magnification a small relative panel defect can exceed the
    # entire absolute allowance. The solver must reuse the contacts and
    # return the finer value with its measured absolute error.
    params = (.9552794280996829, 1./.00020347599789383324, .0002267591270718889,
              .00011826277882849611, -.0006740299544854421, .5, 1.e-4)
    report = subprocess.check_output([reporter,"--value-budget"], text=True,
                                     input=" ".join(map(repr, params))+"\n").split()
    success = len(report)==5 and "error" not in report and 0<float(report[-1])<=params[-1]
    print(json.dumps(dict(case="absolute LD budget", result=report[3:], passed=success)), flush=True)
    failures += not success
    # Form the physical numerator and denominator directly in exact rational
    # arithmetic. Two crossings close to a lens can cancel even in binary128.
    variable = sp.Symbol("r", real=True)
    Q = sp.Rational
    for a,q,rho,theta in ((.6,1.e12,.01,0.),(1.5,1.e-12,1.e-6,math.pi)):
        params = (a,q,rho,0.,0.,theta)
        report = subprocess.check_output([reporter,"--ray-count"], text=True,
                                         input=" ".join(map(repr, params))+"\n").split()
        m,X,Y = [Q(float(v)) for v in report[:3]]
        e = Q(math.cos(theta))+sp.I*Q(math.sin(theta))
        pole = variable-Q(a)*e
        N = (e*(variable**2-m)-(X+sp.I*Y)*variable)*pole-(1-m)*e*variable
        D = Q(rho)*variable*pole
        polynomial = sp.Poly(sp.expand(N*sp.conjugate(N)-D*sp.conjugate(D)),variable)
        count = int(polynomial.count_roots(0,sp.oo))
        success = report[3:]==[str(count)]
        print(json.dumps(dict(case="planetary half-ray",q=q,expected=count,passed=success)),flush=True)
        failures += not success
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reporter", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fast", action="store_true", help="exercise the fast projection hints alone")
    mode.add_argument("--boxes-only", action="store_true", help="run the projection box and sector regressions")
    mode.add_argument("--errors-only", action="store_true", help="compare angular flux and derivative error estimates")
    args = parser.parse_args()
    if args.errors_only:
        return int(bool(check_errors(args.reporter.resolve())))
    failures = 0 if args.fast else check_certificates(args.reporter.resolve())
    if args.boxes_only:
        return int(bool(failures))
    if not args.fast:
        failures += check_errors(args.reporter.resolve())
    for case, (s, q, rho, x, y) in CASES.items():
        for dx, dy, rs, origin, params in configurations(case, s, q, rho, x, y):
            command = [args.reporter.resolve()] + (["--fast"] if args.fast else [])
            report = subprocess.check_output(command,
                input=" ".join(map(repr, params))+"\n", text=True).split()
            m, X, Y = map(float, report[:3])
            exact, expected_counts = projection_cuts(s, m, X, Y, rho*rs, with_counts=True)
            result = dict(case=case, dx=dx, dy=dy, rs=rs, origin=origin, expected=len(exact))
            details, success = compare_contacts(report[3:], exact, expected_counts)
            result.update(details)
            result["pass"] = success
            print(json.dumps(result), flush=True)
            failures += not success
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
