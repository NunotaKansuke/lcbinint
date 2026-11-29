"""Direct slice reference in only the unresolved junction row slabs."""
import json,math
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from .row_geometry_cause_audit import interval_width
from .critical_height_residual_audit import graph,local_turn


def evaluate(item):
    r=item['input'];events=item['events'];h=events[0]['cell_spacing'];flux=math.pi*r['rho']**2;rows,before,after=graph(events)
    turns=[]
    for i,e in enumerate(events):
        for direction,opposite in ((1,before),(-1,after)):
            if opposite[i]:continue
            try:
                residual,info=local_turn(r,e,direction);turns.append(dict(status='resolved',residual=residual,**info))
            except (ValueError,RuntimeError,ZeroDivisionError):pass
    patch_rows=set()
    for i,e in enumerate(events):
        if len(before[i])>1 or len(after[i])>1:
            patch_rows.update(e['iy']+d for d in range(-2,3))
        # Include short terminal runs whose extremum was dropped by four-row fitting.
        for direction,links,opposite in ((1,after,before),(-1,before,after)):
            if opposite[i]:continue
            n=i;count=1
            while count<4 and len(links[n])==1 and len(opposite[links[n][0]])==1:n=links[n][0];count+=1
            if count<4:patch_rows.update(e['iy']+d for d in range(-2,3))
    # Non-smooth geometry can cross a whole row interval without changing
    # sampled run count. Rank single-grid fourth differences to locate it.
    areas={iy:sum(events[j]['midpoint_area'] for j in indices) for iy,indices in rows.items()}
    defects=[]
    for iy in rows:
        value=abs(sum(c*areas.get(iy+d,0.) for c,d in zip((1,-4,6,-4,1),(-2,-1,0,1,2))))
        defects.append((value,iy))
    for value,iy in sorted(defects,reverse=True)[:4]:patch_rows.update(iy+d for d in range(-2,3))
    if not patch_rows:return None
    patches=[]
    for y in sorted(patch_rows):
        if patches and y==patches[-1][-1]+1:patches[-1].append(y)
        else:patches.append([y])
    original=0.;reference=0.;uncertainty=0.;tail=0
    for patch in patches:
        indices=[j for y in range(patch[0]-2,patch[-1]+3) for j in rows.get(y,[])];pieces=sorted(((events[j]['lo']-2)*h,(events[j]['hi']+2)*h) for j in indices)
        windows=[]
        for lo,hi in pieces:
            if windows and lo<=windows[-1][1]:windows[-1][1]=max(windows[-1][1],hi)
            else:windows.append([lo,hi])
        def width(y):
            e=dict(iy=y/h,cell_spacing=h);return sum(interval_width(r,e,lo,hi)[0] for lo,hi in windows)
        lo=(patch[0]-.5)*h;hi=(patch[-1]+.5)*h
        cuts=sorted([lo,hi]+[t['y'] for t in turns if t['status']=='resolved' and 'y' in t and lo<t['y']<hi])
        for a,b in zip(cuts,cuts[1:]):
            # Cosine substitution regularizes both endpoint square roots.
            def integrand(theta):
                y=a+(b-a)*.5*(1-math.cos(theta));return width(y)*(b-a)*.5*math.sin(theta)
            value,error=quad(integrand,0,math.pi,epsabs=flux*1e-10,epsrel=1e-7,limit=70);reference+=value;uncertainty+=error
        original+=sum(events[j]['outer_corrected_area'] for y in patch for j in rows.get(y,[]))
        # Midpoint remainder for the complementary, smooth panels.
        eps=h*1e-3
        derivative_lo=(width(lo+eps)-width(lo-eps))/(2*eps)
        derivative_hi=(width(hi+eps)-width(hi-eps))/(2*eps)
        tail-=h*h*(derivative_hi-derivative_lo)/24
    remaining=sum(t['residual'] for t in turns if t['status']=='resolved' and ('y' not in t or not any((p[0]-.5)*h<t['y']<(p[-1]+.5)*h for p in patches)))
    # Bennett weights away from patch slabs.
    remaining-=sum((e['outer_weight']-1)*e['midpoint_area'] for e in events if e['iy'] not in patch_rows)
    correction=(reference-original+tail+remaining)/flux
    value=r['magnification']+correction
    return dict(input=r,patches=patches,patch_rows=len(patch_rows),correction=correction,corrected_error=abs(value-r['reference']),original_error=r['absolute_error'],patch_reference_uncertainty=uncertainty/flux,tail=tail/flux)

def main():
    base=Path('tests/diagnostics/results/recal2026');results=[]
    failed=json.loads((base/'critical-height-residual-20261013-v2/summary.json').read_text())['rows'];keys=[row['input']['key'] for row in failed if row['corrected_error']>row['input']['absolute_error']]
    for name in ('cartesian-residual-diagnostic-20261013-v2','cartesian-endpoint-holdout-20261013-v1'):
        for item in json.loads((base/name/'traces.json').read_text()):
            if item['input']['key'] not in keys:continue
            result=evaluate(item);results.append(result);print(result,flush=True)
    out=base/'junction-patch-reference-20261013-v2';out.mkdir(exist_ok=False);(out/'summary.json').write_text(json.dumps(results,indent=2,default=lambda v:v.item())+'\n')
if __name__=='__main__':main()
