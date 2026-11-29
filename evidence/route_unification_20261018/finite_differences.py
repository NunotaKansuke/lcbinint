"""Step-size checks using the same value engine at stricter value tolerance."""
from pathlib import Path
import json
import os
import sys

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.meta_path[:] = [f for f in sys.meta_path if "editable" not in getattr(f,"__module__","")]
sys.path.insert(0,str(ROOT/"build-route-unified"))
import numpy as np
import lcbinint as lc


def model(limb, tol):
    return lc.LightCurve(lens="binary",options=lc.Options(
        param_type="vbm",finite_source_backend="algebraic_boundary",
        finite_source_tol=tol,finite_source_reltol=tol),
        limb_darkening=lc.LimbDarkening.linear(limb))


rows=[]
for number, index, keys in [(81,12,["u0","rho"]),(117,None,["t0","q","alpha","s"])]:
    case=json.loads((ROOT/f"evidence/holonomic/stress_20261015/case_{number:03}.json").read_text())
    p=case["params"]
    t=(-p["rho"]*p["tE"]-1e-5) if index is None else np.linspace(-case["span"],case["span"],33)[index]*p["tE"]
    coarse=model(case["limb"],1e-3);strict=model(case["limb"],1e-7)
    result=coarse([t],p,with_gradient=True,with_diagnostics=True)
    for key in keys:
        column=result.gradient_parameters.index(key)
        steps=([1e-6,3e-6,1e-5] if key=="t0" else
               [1e-4,3e-4,1e-3] if key=="alpha" else
               [p[key]*f for f in (.001,.003,.01)] if key!="u0" else
               [p["rho"]*f for f in (.001,.003,.01)])
        derivatives=[];flags=[]
        for h in steps:
            plus=dict(p);minus=dict(p);plus[key]+=h;minus[key]-=h
            a=strict([t],plus,with_diagnostics=True);b=strict([t],minus,with_diagnostics=True)
            derivatives.append(float((a.magnifications[0]-b.magnifications[0])/(2*h)))
            flags.append(dict(value_converged=bool(a.value_converged[0] and b.value_converged[0]),
                              support_certified=bool(a.support_certified[0] and b.support_certified[0])))
        row=dict(case=number,time=t,parameter=key,gradient=float(result.gradients[0,column]),
                 steps=steps,finite_differences=derivatives,reference_flags=flags,
                 gradient_valid=bool(result.gradient_valid[0]))
        rows.append(row);print(json.dumps(row),flush=True)
        (OUT/"finite_differences.json").write_text(json.dumps(rows,indent=2)+"\n")

# Earlier notebook spike: test the actual value engine in the full neighborhood.
p=dict(t0=0.,u0=-1e-5,tE=10.,alpha=.5,rho=.5,q=.001,s=.6)
times=np.array([-.704,-.700,-.696])
coarse=model(.5,1e-3);strict=model(.5,1e-7)
result=coarse(times,p,with_gradient=True,with_diagnostics=True)
for key in ("u0","alpha","s"):
    steps=[1e-4,3e-4,1e-3]
    references=[]
    for h in steps:
        plus=dict(p);minus=dict(p);plus[key]+=h;minus[key]-=h
        a=strict(times,plus);b=strict(times,minus)
        references.append(((a.magnifications-b.magnifications)/(2*h)).tolist())
    row=dict(case="former_spike",times=times.tolist(),parameter=key,
             gradient=result.gradients[:,result.gradient_parameters.index(key)].tolist(),
             steps=steps,finite_differences=references,
             gradient_valid=result.gradient_valid.tolist())
    rows.append(row);print(json.dumps(row),flush=True)
(OUT/"finite_differences.json").write_text(json.dumps(rows,indent=2)+"\n")
