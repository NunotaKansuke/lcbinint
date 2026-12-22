"""Compare the standalone uniform polar kernel with VBM at epoch zero.

Build polar.cpp as a C++17 shared library with -O3 -fPIC and -I<repo>/src.
Run compare.py LIBRARY [CASE ...] pinned to one CPU. With no IDs it tests
every sampled_caustic_contact input. VBM lens initialization is outside
timing, both timed calls operate on one source and both include integration.
"""
import argparse
import ctypes as C
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import VBMicrolensing as V


def compare(path, polar):
    record = json.loads(path.read_text())
    p = record["params"]
    s, q, q2, rho = (p[key] for key in ("s", "q", "q2", "rho"))
    bx = p["sep2"] * math.cos(p["ang"])
    by = p["sep2"] * math.sin(p["ang"])
    t = -p["t0"] / p["tE"]
    x = p["u0"] * math.sin(p["alpha"]) - t * math.cos(p["alpha"]) + s*q/(1+q)
    y = -p["u0"] * math.cos(p["alpha"]) - t * math.sin(p["alpha"])
    total = 1 + q + q2
    work, error = C.c_int(), C.c_double()
    args = x, y, rho, q/total, q2/total, s, bx, by, .001, C.byref(work), C.byref(error)
    vbm = V.VBMicrolensing()
    vbm.SetLensGeometry([0., 0., 1., s, 0., q, bx, by, q2])
    vbm.Tol = vbm.RelTol = .001
    calls = (lambda: polar(*args), lambda: vbm.MultiMag(x, y, rho))
    times = [[], []]
    values = [None, None]
    for j in range(8):
        for i in ((0, 1) if j % 2 else (1, 0)):
            start = perf_counter_ns()
            for _ in range(2):
                values[i] = calls[i]()
            times[i].append((perf_counter_ns()-start)/2e6)
    vbm.Tol = vbm.RelTol = 1e-7
    return dict(case=record["name"], offset=record["offset"], polar_ms=median(times[0][1:]),
                vbm_ms=median(times[1][1:]), polar=values[0], vbm=values[1],
                reference=vbm.MultiMag(x, y, rho), error=error.value, cells=work.value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("cases", type=int, nargs="*")
    args = parser.parse_args()
    bank = Path(__file__).resolve().parents[2] / "evidence/triple_event_precision_20261029/inputs"
    polar = C.CDLL(str(args.library.resolve())).polar
    polar.restype = C.c_double
    polar.argtypes = [C.c_double]*9 + [C.POINTER(C.c_int), C.POINTER(C.c_double)]
    paths = [bank / f"{i:04d}.json" for i in args.cases] or sorted(bank.glob("[0-9]*.json"))
    for path in paths:
        if json.loads(path.read_text())["family"] == "sampled_caustic_contact":
            print(json.dumps(compare(path, polar)), flush=True)


if __name__ == "__main__":
    main()
