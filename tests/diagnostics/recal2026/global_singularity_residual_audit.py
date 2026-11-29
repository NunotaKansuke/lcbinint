"""Global endpoint expansion: avoid truncating sqrt residual to two rows."""
import json,math
from pathlib import Path
import numpy as np
import mpmath as mp
from .lens_endpoint_model_audit import chains,fast_model

mp.mp.dps=25

def singular_residual(es):
    h=es[0]['cell_spacing'];width=np.array([e['midpoint_area']/h for e in es]);model=fast_model(width,h,[e['outer_weight'] for e in es[:2]])
    if model is None:return None
    eta=model['eta'];v=width**2;c2=.5*(v[2]-2*v[1]+v[0]);c1=v[1]-v[0]-c2;linear=c1-2*eta*c2
    a=math.sqrt(linear);b=c2/(2*a)
    residual=-h*(a*float(mp.zeta(-.5,eta))+b*float(mp.zeta(-1.5,eta)))
    residual-=sum((e['outer_weight']-1)*e['midpoint_area'] for e in es[:2])
    return residual

def estimate(events):
    outer=0.;tips=0
    for direction,es in chains(events):
        residual=singular_residual(es)
        if residual is not None:outer+=residual;tips+=1
    rows={}
    for e in events:rows.setdefault(e['iy'],[]).append(e)
    gaps=[]
    for iy,es in rows.items():
        ordered=sorted(es,key=lambda e:e['lo'])
        for left,right in zip(ordered,ordered[1:]):
            h=left['cell_spacing'];width=(right['lo']-right['left_fraction']-left['hi']-left['right_fraction'])*h
            if width>0:gaps.append(dict(iy=iy,lo=left['hi'],hi=right['lo'],midpoint_area=h*width,cell_spacing=h,outer_weight=1.))
    gap=0.;gap_tips=0
    for direction,es in chains(gaps):
        first=es[0];parents=rows.get(first['iy']-direction,[])
        if not any(p['lo']<=first['lo'] and p['hi']>=first['hi'] for p in parents):continue
        residual=singular_residual(es)
        if residual is not None:gap-=residual;gap_tips+=1
    return dict(outer=outer,gap=gap,total=outer+gap,tips=tips,gap_tips=gap_tips)

def main():
    base=Path('tests/diagnostics/results/recal2026');rows=[]
    for name in ('cartesian-residual-diagnostic-20261013-v2','cartesian-endpoint-holdout-20261013-v1'):
        for item in json.loads((base/name/'traces.json').read_text()):
            r=item['input']
            if r['c']!=0:continue
            candidate=estimate(item['events']);correction=candidate['total']/(math.pi*r['rho']**2);value=r['magnification']+correction
            rows.append(dict(input=r,candidate=candidate,correction=correction,corrected_value=value,corrected_error=abs(value-r['reference'])))
    stats=[]
    for n in (16,64):
        group=[r for r in rows if r['input']['nbin']==n];ratios=[r['corrected_error']/r['input']['absolute_error'] for r in group]
        stats.append(dict(nbin=n,cases=len(group),improved=sum(v<1 for v in ratios),median_ratio=float(np.median(ratios)),worst_ratio=max(ratios)))
    out=base/'global-singularity-residual-20261013-v2';out.mkdir(exist_ok=False);(out/'summary.json').write_text(json.dumps(dict(rows=rows,stats=stats,scope='Global endpoint asymptotic residual, not certified'),indent=2,default=lambda v:v.item())+'\n');print(stats)

if __name__=='__main__':main()
