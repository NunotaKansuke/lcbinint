"""Bounded numerical audit against the exact, unshifted caustic factor.

This measures sampled certificate consistency, not global completeness or
integration accuracy. Run as a module with an explicit native build.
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
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    root=Path(__file__).resolve().parents[3]
    paths=("src/lcbinint/magnification/binary_image_discriminant.cpp",
        "src/lcbinint/magnification/binary_image_discriminant.hpp",
        "src/lcbinint/magnification/caustic_factor_generated.hpp",
        "src/lcbinint/math/filtered_ball.hpp","src/lcbinint/math/outward_interval.hpp",
        "python/lcbinint_pybind.cpp","tests/diagnostics/recal2026/source_box_algebra_audit.py",
        "tests/diagnostics/recal2026/caustic_factor_exact.json")
    manifest={}
    for path in paths:
        data=(root/path).read_bytes();target=args.output/"source-snapshot"/path
        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
        manifest[path]=hashlib.sha256(data).hexdigest()
    (args.output/"source-manifest.json").write_text(json.dumps(manifest,indent=2))
    os.environ["LCBININT_PROBE_BUILD"]=str(args.build.resolve())
    from .probe_build import activate
    native=activate()._lcbinint
    import mpmath as mp
    import numpy as np
    mp.mp.dps=100
    formula=Path(__file__).with_name("caustic_factor_exact.json")
    terms=json.loads(formula.read_text())["terms"]
    rng=np.random.default_rng(20261012)
    records=[];mismatches=[];resolved=checks=0
    geometries=((1.3,1e-4),(1.1,1e-5),(.6,.3),(1.,1.),(2.,.1),(1.3,1e4))
    for s,q in geometries:
        l=mp.mpf(s);qi=mp.mpf(q);qs=qi if qi<1 else 1/qi;nu=qs/(1+qs)
        coeff=[[mp.mpf(0) for _ in range(9)] for _ in range(17)]
        for term in terms:
            a,b,x,y=term["powers"]
            coeff[x][y//2]+=mp.mpf(term["numerator"])/term["denominator"]*l**a*nu**b
        def exact_value(x,y):
            x=(mp.mpf(x) if q<1 else -mp.mpf(x))+l*nu
            y2=mp.mpf(y)**2;value=mp.mpf(0)
            for i in range(16,-1,-1):
                row=coeff[i][(16-i)//2]
                for j in range((16-i)//2-1,-1,-1): row=row*y2+coeff[i][j]
                value=value*x+row
            return value
        rho=1e-4 if min(q,1/q)<1e-3 else .03
        for index in range(120):
            center=0 if index%2 else s-1/s
            if q>=1: center=-center
            x=float(center+rng.uniform(-2,2)*rho)
            y=0. if index%10==0 else float(rng.uniform(-2,2)*rho)
            attempts=[]
            for _ in range(12):
                cell=native._binary_source_box(s,q,x,y,rho)
                attempts.append(cell)
                if cell["enclosure_evaluations"]>1:
                    raise RuntimeError("incremental enclosure budget exceeded")
                if cell["image_count"]>=0: break
            record=dict(s=s,q=q,source=[x,y],rho=rho,attempts=attempts)
            records.append(record)
            if cell["image_count"]<0: continue
            resolved+=1
            lx,ly=cell["lower"];ux,uy=cell["upper"]
            for px in (lx,(lx+ux)/2,ux):
                for py in (ly,(ly+uy)/2,uy):
                    value=exact_value(px,py)
                    count=5 if value<0 else 3 if value>0 else -1
                    physical=native._binary_safety_diagnostic(s,q,px,py).image_count
                    checks+=1
                    if count!=cell["image_count"] or physical!=count:
                        mismatches.append(dict(s=s,q=q,point=[px,py],box=cell,
                            exact_count=count,physical_count=physical,value=str(value)))
    extension=Path(native.__file__)
    result=dict(status="SAMPLED_CONSISTENCY_ONLY",seed=20261012,decimal_precision=100,
        extension=str(extension),extension_sha256=hashlib.sha256(extension.read_bytes()).hexdigest(),
        formula_sha256=hashlib.sha256(formula.read_bytes()).hexdigest(),
        resolved_boxes=resolved,point_checks=checks,mismatches=mismatches,records=records)
    (args.output/"audit.json").write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!="records"},indent=2))
    if mismatches: raise SystemExit("sampled certificate mismatch; retain artifacts")


if __name__=="__main__": main()
