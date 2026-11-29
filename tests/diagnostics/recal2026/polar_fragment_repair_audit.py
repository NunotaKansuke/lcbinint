"""Reproduce the two warmup lattice omissions and their reflected cases."""
import argparse, hashlib, json, os, re, subprocess, sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--worker',choices=('baseline','critical','certified','grid-certified'));a=p.parse_args()
    if not a.worker:
        a.output.mkdir(parents=True,exist_ok=False)
        for mode in ('baseline','critical','certified','grid-certified'):
            with (a.output/(mode+'.log')).open('w') as log:subprocess.run([sys.executable,'-m','tests.diagnostics.recal2026.polar_fragment_repair_audit','--output',str(a.output),'--worker',mode],stdout=log,stderr=subprocess.STDOUT,check=True)
        datasets={m:json.loads((a.output/(m+'.json')).read_text()) for m in ('baseline','critical','certified','grid-certified')}
        if len({d['native_sha256'] for d in datasets.values()})!=1:raise RuntimeError('native changed')
        traces={m:[dict(re.findall(r'(\w+)=([^\s]+)',l)) for l in (a.output/(m+'.log')).read_text().splitlines() if l.startswith('POLAR_SEED_TRACE')] for m in datasets}
        summary=dict(native_sha256=datasets['certified']['native_sha256'],cases=len(datasets['baseline']['rows']))
        for mode in ('critical','certified','grid-certified'):
            b,c=datasets['baseline']['rows'],datasets[mode]['rows']
            if [r['input'] for r in b]!=[r['input'] for r in c]:raise RuntimeError('input mismatch')
            summary[mode]=dict(maximum_relative_difference=max(abs(x['value']-y['value'])/abs(x['value']) for x,y in zip(b,c)),lattice_mismatches=sum(x['cells']!=y['cells'] or x['signature']!=y['signature'] for x,y in zip(traces['baseline'],traces[mode])),fragment_repairs=sum(r['counters'].get('polar_fragment_repairs',0) for r in c))
        (a.output/'summary.json').write_text(json.dumps(summary,indent=2));print(summary,flush=True);return
    for key in list(os.environ):
        if key.startswith('LCBININT_') and key!='LCBININT_PROBE_BUILD':os.environ.pop(key)
    os.environ.update(LCBININT_PROBE_STATS='1',LCBININT_POLAR_SEED_TRACE='1',LCBININT_POLAR_GEOMETRY_GRID='1',LCBININT_CARTESIAN_GEOMETRY_OUTER_GUARD='1')
    if a.worker!='baseline':os.environ.update(LCBININT_REPRESENTATIVE_PROBES='critical-seeds',LCBININT_CAUSTIC_FACTOR='1')
    if a.worker in ('certified','grid-certified'):os.environ['LCBININT_CRITICAL_SUPPORT_CERTIFICATE']='1'
    if a.worker=='grid-certified':os.environ.update(LCBININT_SEED_LATTICE_CERTIFICATE='1',LCBININT_GRID_REPAIR_TRACE='1')
    from .probe_build import activate
    lc=activate();import numpy as np;rows=[]
    for n in (16,64):
        for xs,ys in ((1,1),(1,-1),(-1,1),(-1,-1)):
            x=xs*.012725093072080695;y=ys*.0044537825752281948
            params=dict(t0=0.,tE=1.,u0=y,alpha=0.,s=.6,q=.3,rho=.089075651504564007,limb_darkening_c=.5)
            curve=lc.LightCurve(lens='binary',options=lc.Options(coordinates='vbm',nbin=n,max_source_bins=n,inverse_ray_grid='polar',point_source_threshold=0.,hexadecapole_threshold=0.,adaptive_hex_threshold=0.))
            lc._lcbinint.reset_probe_counters();info=curve.info(np.array([x]),**params)
            rows.append(dict(input=dict(x=x,params=params,nbin=n),value=float(info.finite_source_magnifications[0]),converged=bool(info.finite_source_converged[0]),counters=dict(lc._lcbinint.probe_counters())))
    (a.output/(a.worker+'.json')).write_text(json.dumps(dict(rows=rows,native_sha256=hashlib.sha256(Path(lc._lcbinint.__file__).read_bytes()).hexdigest()),indent=2))

if __name__=='__main__':main()
