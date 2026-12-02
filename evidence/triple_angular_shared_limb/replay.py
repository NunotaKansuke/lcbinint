"""Replay every measured uniform finite-source epoch against the saved radial reference."""
import ctypes
import json
import math
import sys
from pathlib import Path

directory = Path(__file__).resolve().parent
inputs = directory.parent / "triple_event_precision_20261029" / "inputs"
kernel = ctypes.CDLL(str(Path(sys.argv[1]).resolve())).verified
pointer = ctypes.POINTER(ctypes.c_double)
kernel.argtypes = [pointer, ctypes.c_double, ctypes.c_int, ctypes.c_int, pointer, ctypes.c_int, pointer]
kernel.restype = ctypes.c_int
checked = 0
worst = 0.0
for filename in ("paired40.jsonl", "holdout.jsonl", "refinement/fresh.jsonl"):
    for line in (directory / "results" / filename).read_text().splitlines():
        record = json.loads(line)
        if not record.get("support", True):
            continue
        event = json.loads((inputs / f"{record['key']:04d}.json").read_text())
        p = event["params"]
        tau = (event["epochs"][record["epoch"]] - p["t0"]) / p["tE"]
        q, s, angle = p["q"], p["s"], p["alpha"]
        mass = 1 + q + p["q2"]
        params = (ctypes.c_double * 8)(
            s*q/(1+q) - tau*math.cos(angle) + p["u0"]*math.sin(angle),
            -tau*math.sin(angle) - p["u0"]*math.cos(angle),
            p["rho"], q/mass, p["q2"]/mass, s,
            p["sep2"]*math.cos(p["ang"]), p["sep2"]*math.sin(p["ang"]),
        )
        output = (ctypes.c_double * 12)()
        status = kernel(params, 0, 0, 16, None, 0, output)
        error = abs(output[0]/record["reference"] - 1)
        if status <= 0 or not record["converged"] or not error <= 1e-5:
            raise RuntimeError((record["key"], record["epoch"], status, error))
        checked += 1
        worst = max(worst, error)
print(f"{checked} epochs passed, maximum relative error {worst:.3g}")
