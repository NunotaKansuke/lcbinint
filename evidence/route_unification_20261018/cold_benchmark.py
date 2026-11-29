"""Paired timings in fresh workers: no target-dependent state crosses curves."""
from pathlib import Path
import json
import os
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"


def worker(phase, case, mode):
    import numpy as np
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    record = json.loads((HERE / "after" / (case+".json")).read_text())
    times = np.load(HERE / "after" / (case+".npz"))["times"]
    p, limb = record["params"], record["limb"]
    if mode == "vbm":
        import VBMicrolensing
        v = VBMicrolensing.VBMicrolensing()
        v.Tol = v.RelTol = 1e-3
        v.a1, v.a2 = limb, 0.
        vp = [np.log(p["s"]),np.log(p["q"]),p["u0"],p["alpha"],
              np.log(p["rho"]),np.log(p["tE"]),p["t0"]]
        start = time.perf_counter()
        values = np.asarray(v.BinaryLightCurve(vp,times.tolist())[0])
        elapsed = time.perf_counter()-start
        expected = np.load(HERE / "after" / (case+".npz"))["value"]
        return dict(ms=1e3*elapsed, max_relative_difference=float(np.max(
            np.abs(values-expected)/np.maximum(1.,np.abs(values)))))
    build = (HERE / "before-package") if phase == "before" else ROOT / "build-route-unified"
    sys.meta_path[:] = [f for f in sys.meta_path if "editable" not in getattr(f,"__module__","")]
    sys.path.insert(0,str(build))
    import lcbinint as lc
    model = lc.LightCurve(lens="binary", options=lc.Options(
        param_type="vbm",nbin="auto",finite_source_backend="algebraic_boundary",
        finite_source_tol=1e-3,finite_source_reltol=1e-3),
        limb_darkening=lc.LimbDarkening.linear(limb))
    # Initialize code and parameter-independent quadrature tables with another lens.
    # The target caustic, image seeds and radial mesh have never been evaluated.
    unrelated = dict(t0=0.,u0=.001,tE=1.,alpha=.5,rho=.1,q=.1,s=1.1)
    model([0., .01],unrelated)
    model([0., .01],unrelated,with_gradient=True)
    start = time.perf_counter()
    result = model(times,p,with_gradient=(mode=="gradient"))
    elapsed = time.perf_counter()-start
    return dict(ms=1e3*elapsed,finite=int(np.isfinite(result.magnifications).sum()))


if len(sys.argv)>1:
    print(json.dumps(worker(*sys.argv[1:])))
else:
    results = {}
    for case in ["point","crossing_uniform","crossing_ld","wide_ld","case_107","case_117_contact"]:
        row = {phase:{mode:[] for mode in ("value","gradient")} for phase in ("before","after")}
        for repetition in range(5):
            for phase in (("before","after") if repetition%2==0 else ("after","before")):
                for mode in ("value","gradient"):
                    p = subprocess.run([sys.executable,__file__,phase,case,mode],capture_output=True,text=True,timeout=30,check=True)
                    row[phase][mode].append(json.loads(p.stdout))
        if case != "case_117_contact":
            row["vbm"] = [json.loads(subprocess.run(
                [sys.executable,__file__,"after",case,"vbm"],capture_output=True,
                text=True,timeout=20,check=True).stdout) for _ in range(3)]
        row["median_ms"] = {phase:{mode:statistics.median(x["ms"] for x in row[phase][mode])
                                  for mode in ("value","gradient")} for phase in ("before","after")}
        if "vbm" in row: row["vbm_median_ms"] = statistics.median(x["ms"] for x in row["vbm"])
        results[case] = row
        (HERE/"cold_timing.json").write_text(json.dumps(results,indent=2)+"\n")
        print(case,row["median_ms"],flush=True)
