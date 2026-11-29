"""Independent, bounded VBM reference at the seed-sensitive pilot epochs.

Select epochs from a saved pilot; do not infer population accuracy from these
deliberately selected rows. No new lcbinint resolution ladder is evaluated.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build",type=Path,required=True)
    parser.add_argument("--pilot",type=Path,required=True)
    parser.add_argument("--select-from",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"audit-script.py").write_bytes(Path(__file__).read_bytes())
    os.environ["LCBININT_PROBE_BUILD"]=str(args.build.resolve())
    from .probe_build import activate
    lc=activate();native=lc._lcbinint
    import numpy as np
    import VBMicrolensing
    from .geometry import caustic_branches
    from .probe_corpus import _branch_extent
    originals=[json.loads((args.pilot/f"{mode}.json").read_text()) for mode in ("baseline","critical")]
    selection=[json.loads((args.select_from/f"{mode}.json").read_text()) for mode in ("baseline","critical")]
    rows=[];frame_failures=[]
    vbm=VBMicrolensing.VBMicrolensing();vbm.a1=.5;vbm.SetLDprofile(vbm.LDlinear)
    for baseline,candidate,sel_a,sel_b in zip(originals[0]["samples"],originals[1]["samples"],
        selection[0]["samples"],selection[1]["samples"]):
        if baseline["grid"]!="cartesian": continue
        differences=[(abs(a-b)/abs(a),repeat,index)
            for repeat,(av,bv) in enumerate(zip(sel_a["magnifications"],sel_b["magnifications"]))
            for index,(a,b) in enumerate(zip(av,bv))]
        _,repeat,index=max(differences)
        s,q,rho=baseline["s"],baseline["q"],baseline["rho"]
        branch=max(caustic_branches(s,q),key=_branch_extent);extent=_branch_extent(branch)
        x=float(np.linspace(branch.mean(axis=0)[0]-.75*extent,branch.mean(axis=0)[0]+.75*extent,64)[index])
        y=float(branch.mean(axis=0)[1]+(repeat-1)*.12*rho)
        point=native._binary_safety_diagnostic(s,1/q,x,y).magnification
        vbm_point=vbm.BinaryMag0(s,q,-x,y)
        frame_error=abs(point-vbm_point)/max(abs(point),abs(vbm_point),1.)
        if frame_error>1e-8: frame_failures.append(dict(s=s,q=q,x=x,y=y,error=frame_error))
        references=[]
        for tolerance in (1e-7,1e-8):
            vbm.RelTol=tolerance;vbm.Tol=tolerance
            references.append(float(vbm.BinaryMagDark(s,q,-x,y,rho,tolerance)))
        reference=references[-1]
        values=[model["magnifications"][repeat][index] for model in (baseline,candidate)]
        rows.append(dict(s=s,q=q,rho=rho,nbin=baseline["nbin"],repeat=repeat,index=index,x=x,y=y,
            selection="maximum old seed-sensitive difference in this workload",
            point_frame_relative_difference=frame_error,references=references,
            reference_stability=abs(references[0]-reference)/abs(reference),
            baseline=values[0],candidate=values[1],
            baseline_relative_error=abs(values[0]-reference)/abs(reference),
            candidate_relative_error=abs(values[1]-reference)/abs(reference)))
    binaries={str(p):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in Path(VBMicrolensing.__file__).parent.glob("*.so")}
    result=dict(status="SELECTED_ROWS_ONLY",pilot=str(args.pilot.resolve()),selection=str(args.select_from.resolve()),
        input_hashes={str(directory/name):hashlib.sha256((directory/name).read_bytes()).hexdigest()
            for directory in (args.pilot,args.select_from) for name in ("baseline.json","critical.json")},
        extension=str(native.__file__),extension_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
        vbm_module=str(VBMicrolensing.__file__),vbm_binaries=binaries,frame_failures=frame_failures,rows=rows)
    (args.output/"reference.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    if frame_failures: raise SystemExit("reference frame audit unresolved; retain artifacts")


if __name__=="__main__": main()
