"""New source centres/radii: bounded independent VBM holdout."""
import os,json,math,hashlib
from pathlib import Path
import numpy as np
import VBMicrolensing
from .probe_build import activate

def main():
    for key in list(os.environ):
        if key.startswith('LCBININT_') and key!='LCBININT_PROBE_BUILD':os.environ.pop(key)
    os.environ['LCBININT_BOUNDARY_DIAGNOSTICS']='1';os.environ['LCBININT_ROW_RESIDUAL_DIAGNOSTICS']='1';os.environ['LCBININT_DIAGNOSTIC_DISABLE_COMPONENT_REFINEMENT']='1'
    lc=activate();native=lc._lcbinint;vbm=VBMicrolensing.VBMicrolensing();vbm.SetLDprofile(vbm.LDlinear);vbm.a1=0
    base=Path('tests/diagnostics/results/recal2026');source=json.loads((base/'cartesian-root-polish-20261013-v1/traces.json').read_text());original=[t['input'] for t in source if t['input']['position']==0 and t['input']['nbin']==16 and t['input']['c']==0];rows=[]
    for r in original:
        for index,(dx,dy,scale) in enumerate(((.43,.13,.8),(-.43,-.13,.8),(.27,-.21,1.2),(-.27,.21,1.2))):
            x=r['x']+dx*r['rho'];y=r['y']+dy*r['rho'];rho=scale*r['rho'];refs=[]
            point=native._binary_safety_diagnostic(r['s'],1/r['q'],x,y).magnification;assert abs(point-vbm.BinaryMag0(r['s'],r['q'],-x,y))<1e-8*max(point,1)
            for tol in (1e-7,1e-8):
                vbm.Tol=tol;vbm.RelTol=tol;refs.append(float(vbm.BinaryMagDark(r['s'],r['q'],-x,y,rho,tol)))
            assert all(math.isfinite(v) for v in refs)
            for n in (16,64):
                out=native.binary_cartesian_trace(x,y,s=r['s'],q=1/r['q'],rho=rho,source_bins=n);assert out['complete'];candidate=out['row_residual_candidate'];baseline=out['magnification'];os.environ.pop('LCBININT_ROW_RESIDUAL_DIAGNOSTICS');off=native.binary_cartesian_trace(x,y,s=r['s'],q=1/r['q'],rho=rho,source_bins=n);assert off['magnification']==baseline;os.environ['LCBININT_ROW_RESIDUAL_DIAGNOSTICS']='1';value=baseline+candidate['signed_area_residual']/(math.pi*rho*rho)
                rows.append(dict(s=r['s'],q=r['q'],x=x,y=y,rho=rho,index=index,nbin=n,references=refs,reference_stability=abs(refs[1]-refs[0]),baseline=baseline,baseline_error=abs(baseline-refs[-1]),corrected_error=abs(value-refs[-1]),candidate=candidate))
    stats=[]
    for n in (16,64):
        group=[r for r in rows if r['nbin']==n];ratios=[r['corrected_error']/r['baseline_error'] for r in group]
        stats.append(dict(nbin=n,cases=len(group),improved=sum(v<1 for v in ratios),robustly_improved=sum(r['baseline_error']-r['corrected_error']>2*r['reference_stability'] for r in group),median_ratio=float(np.median(ratios)),worst_ratio=max(ratios),unresolved=sum(r['candidate']['unresolved_extrema']+r['candidate']['unresolved_patches']+r['candidate']['unresolved_images'] for r in group)))
    out=base/'global-residual-fresh-holdout-20261013-v3';out.mkdir(exist_ok=False)
    result=dict(rows=rows,stats=stats,scope='40 new uniform-source conditions, radii0.8/1.2 times baseline, asymptotic diagnostic only',native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),vbm_module=VBMicrolensing.__file__)
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(stats)
if __name__=='__main__':main()
