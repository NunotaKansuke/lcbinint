"""Matched public-API timings; every call includes fresh light-curve geometry."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument("--build", default="build-route-unified")
parser.add_argument("--phase", required=True)
parser.add_argument("--case", required=True)
args = parser.parse_args()
sys.path.insert(0, str(ROOT / args.build))
import numpy as np
package = ROOT / args.build / "lcbinint"
native_spec = importlib.util.spec_from_file_location("lcbinint._lcbinint", next(package.glob("_lcbinint.*.so")))
native = importlib.util.module_from_spec(native_spec)
sys.modules[native_spec.name] = native
native_spec.loader.exec_module(native)
spec = importlib.util.spec_from_file_location("lcbinint", package / "__init__.py", submodule_search_locations=[str(package)])
lc = importlib.util.module_from_spec(spec)
sys.modules["lcbinint"] = lc
spec.loader.exec_module(lc)

if hasattr(os, "sched_setaffinity"):
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
p = dict(t0=0., u0=.3, tE=1., alpha=0., rho=.003, q=.01, s=1.2)
limb = 0.
times = np.linspace(-1., 1., 201)
if args.case.startswith("case_"):
    case_id = args.case[:8]
    case = json.loads((ROOT / "evidence/holonomic/stress_20261015" / (case_id + ".json")).read_text())
    p = case["params"]
    limb = case["limb"]
    times = np.linspace(-case["span"], case["span"], 33) * p["tE"]
    if args.case.endswith("contact"):
        times = -p["rho"] * p["tE"] + np.array([-1e-5, 0., 1e-5])
elif args.case in ("crossing_uniform", "crossing_ld"):
    p.update(u0=.03, alpha=-.08)
    times = np.linspace(-.2, .8, 101)
    limb = .5 if args.case.endswith("ld") else 0.
elif args.case == "wide_ld":
    p.update(s=1.5, q=.001, rho=.001, u0=.05, alpha=1.)
    limb = .5
    times = np.linspace(-1, 1, 101)

curve = lc.LightCurve(lens="binary", options=lc.Options(
    param_type="vbm", nbin="auto", finite_source_backend="algebraic_boundary",
    finite_source_tol=1e-3, finite_source_reltol=1e-3),
    limb_darkening=lc.LimbDarkening.linear(limb))
out = ROOT / "evidence/route_unification_20261018" / args.phase
out.mkdir(parents=True, exist_ok=True)
record = {"case": args.case, "params": p, "limb": limb,
          "module": lc.__file__, "native": lc._native.__file__,
          "native_sha256": hashlib.sha256(Path(lc._native.__file__).read_bytes()).hexdigest()}
raw = {"times": times}
for grad in (False, True):
    samples = []
    for _ in range(3):
        start = time.perf_counter()
        result = curve(times, p, with_gradient=grad, with_diagnostics=True)
        samples.append((time.perf_counter() - start) * 1e3)
    name = "gradient" if grad else "value"
    raw[name] = np.asarray(result.magnifications)
    record[name] = dict(ms=statistics.median(samples), samples_ms=samples,
        finite=int(np.isfinite(raw[name]).sum()), status=np.asarray(result.status).tolist(),
        value_converged=int(np.asarray(result.value_converged).sum()),
        support_certified=int(np.asarray(result.support_certified).sum()),
        nodes=np.asarray(result.diagnostics["node_evaluations"]).tolist(),
        methods=result.diagnostics["finite_source_method_name"],
        stop=result.diagnostics["stop"])
    if grad:
        raw["gradients"] = np.asarray(result.gradients)
        raw["gradient_valid"] = np.asarray(result.gradient_valid)
        record[name]["gradient_parameters"] = result.gradient_parameters
        record[name]["gradient_valid"] = int(np.asarray(result.gradient_valid).sum())
        record[name]["finite_gradients"] = int(np.isfinite(raw["gradients"]).sum())
        record[name]["gradient_stop"] = result.diagnostics.get("gradient_stop", [])
record["max_value_relative_difference"] = float(np.max(np.abs(raw["value"]-raw["gradient"])/np.maximum(1.,np.abs(raw["value"]))))
record["gradient_over_value"] = record["gradient"]["ms"] / record["value"]["ms"]
np.savez(out / (args.case+".npz"), **raw)
(out/(args.case+".json")).write_text(json.dumps(record, indent=2)+"\n")
print(json.dumps({k:record[k] for k in ("case","max_value_relative_difference","gradient_over_value")} | {"value_ms":record["value"]["ms"],"gradient_ms":record["gradient"]["ms"]}), flush=True)
