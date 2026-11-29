"""Combine endpoint model with signed smooth-row residuals; diagnostic only."""
import argparse,json,math,hashlib
from pathlib import Path
import numpy as np
from .lens_endpoint_model_audit import chains,fast_model

SOURCE=Path('tests/diagnostics/results/recal2026/cartesian-residual-diagnostic-20261013-v2/traces.json')
OUT=Path('tests/diagnostics/results/recal2026/endpoint-total-residual-20261013-v2')

def estimate(events):
    endpoint=0.;used=set();panels=0;defects=[]
    key=lambda e:(e['iy'],e['lo'],e['hi'])
    for direction,es in chains(events):
        if any(key(e) in used for e in es[:2]):continue
        h=es[0]['cell_spacing'];width=np.array([e['midpoint_area']/h for e in es])
        model=fast_model(width,h,[e['outer_weight'] for e in es[:2]])
        if model is None:continue
        endpoint+=model['residual'];used.update(key(e) for e in es[:2]);panels+=1;defects.append(model['fourth_defect'])
    rows={}
    for e in events:rows.setdefault(e['iy'],[]).append(e)
    smooth=0.;smooth_abs=0.;unresolved=0
    for e in events:
        if key(e) in used:continue
        neighbours=[]
        for d in (-1,1):
            ns=[f for f in rows.get(e['iy']+d,[]) if e['lo']<=f['hi']+1 and f['lo']<=e['hi']+1]
            neighbours.append(ns)
        if any(len(ns)!=1 for ns in neighbours):unresolved+=1;continue
        prev,nxt=neighbours[0][0],neighbours[1][0]
        # Exclude branch/merge links in both directions.
        if any(sum(f['lo']<=v['hi']+1 and v['lo']<=f['hi']+1 for v in rows[e['iy']])!=1 for f in (prev,nxt)):
            unresolved+=1;continue
        residual=(prev['midpoint_area']-2*e['midpoint_area']+nxt['midpoint_area'])/24
        smooth+=residual;smooth_abs+=abs(residual)
    # A split/merge creates a square-root gap inside an image. Treat its
    # area with a negative sign; outer tips alone omit these panels.
    gaps=[]
    for iy,es in rows.items():
        ordered=sorted(es,key=lambda e:e['lo'])
        for left,right in zip(ordered,ordered[1:]):
            h=left['cell_spacing'];width=(right['lo']-right['left_fraction']-left['hi']-left['right_fraction'])*h
            if width>0:gaps.append(dict(iy=iy,lo=left['hi'],hi=right['lo'],midpoint_area=h*width,cell_spacing=h,outer_weight=1.))
    gap_residual=0.;gap_panels=0
    for direction,es in chains(gaps):
        first=es[0]
        # Only a gap born/closed inside one neighbouring image run qualifies.
        parents=rows.get(first['iy']-direction,[])
        if not any(p['lo']<=first['lo'] and p['hi']>=first['hi'] for p in parents):continue
        h=first['cell_spacing'];model=fast_model(np.array([e['midpoint_area']/h for e in es]),h,[1.,1.])
        if model is None:continue
        gap_residual-=model['residual'];gap_panels+=1
    return dict(gap_residual=gap_residual,gap_panels=gap_panels,endpoint=endpoint,smooth=smooth,smooth_absolute=smooth_abs,total=endpoint+smooth+gap_residual,panels=panels,unresolved_rows=unresolved,max_fourth_defect=max(defects,default=0))

def main():
    global SOURCE,OUT
    parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path,default=SOURCE);parser.add_argument('--output',type=Path,default=OUT);args=parser.parse_args();SOURCE=args.input;OUT=args.output
    OUT.mkdir(exist_ok=False);rows=[]
    for item in json.loads(SOURCE.read_text()):
        r=item['input']
        if r['c']!=0:continue
        estimated=estimate(item['events']);flux=math.pi*r['rho']**2
        corrected=r['magnification']+estimated['total']/flux
        rows.append(dict(input=r,estimated=estimated,corrected_value=corrected,corrected_error=abs(corrected-r['reference']),correction=estimated['total']/flux))
    stats=[]
    for bins in (16,64):
        group=[r for r in rows if r['input']['nbin']==bins];ratios=[r['corrected_error']/r['input']['absolute_error'] for r in group]
        stats.append(dict(nbin=bins,cases=len(group),improved=sum(v<1 for v in ratios),median_error_ratio=float(np.median(ratios)),worst_error_ratio=max(ratios)))
    (OUT/'summary.json').write_text(json.dumps(dict(rows=rows,stats=stats,input_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),scope='Uncertified uniform-source residual candidate; production unchanged'),indent=2)+'\n');print(stats)

if __name__=='__main__':main()
