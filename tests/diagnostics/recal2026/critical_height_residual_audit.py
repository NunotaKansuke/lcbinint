"""Diagnose missing short extrema using direct local boundary equations."""
import json,math
from pathlib import Path
import numpy as np
from scipy.optimize import root,newton
import mpmath as mp
from .global_singularity_residual_audit import singular_residual

mp.mp.dps=25

def graph(events):
    rows={}
    for i,e in enumerate(events):rows.setdefault(e['iy'],[]).append(i)
    before=[[] for e in events];after=[[] for e in events]
    for i,e in enumerate(events):
        for j in rows.get(e['iy']+1,[]):
            f=events[j]
            if e['lo']<=f['hi']+1 and f['lo']<=e['hi']+1:after[i].append(j);before[j].append(i)
    return rows,before,after

def local_turn(r,e,direction,sign=1):
    h=e['cell_spacing'];s=r['s'];m1=1/(1+r['q']);m2=r['q']*m1;zs=complex(r['x'],r['y']);rho=r['rho']
    def values(x,y):
        z=complex(x,y);f=z-m1/(z.conjugate()-s)-m2/z.conjugate()-s*m1-zs;k=m1/(z-s)**2+m2/z**2;kp=-2*m1/(z-s)**3-2*m2/z**3
        fx=1+k.conjugate();fy=1j*(1-k.conjugate());fxx=kp.conjugate();fxy=-1j*kp.conjugate()
        return np.array([abs(f)**2-rho*rho,2*(f.conjugate()*fx).real,2*(f.conjugate()*fy).real,2*(abs(fx)**2+(f.conjugate()*fxx).real),2*((fy.conjugate()*fx)+(f.conjugate()*fxy)).real])
    x0=.5*(e['lo']+e['hi'])*h;y0=e['iy']*h
    sol=root(lambda v:values(*v)[:2],[x0,y0-.5*direction*h],jac=lambda v:np.array([[values(*v)[1],values(*v)[2]],[values(*v)[3],values(*v)[4]]]),tol=1e-10)
    xend,yend=sol.x;g,gx,gy,gxx,gxy=values(xend,yend);eta=direction*(y0-yend)/h;coefficient=-2*direction*gy*h/gxx
    if not sol.success or abs(g)>rho*rho*1e-8 or not 0<eta<1.6 or coefficient<=0 or sign*gxx<=0 or not (e["lo"]-1)*h<xend<(e["hi"]+1)*h:raise ValueError('unresolved extremum')
    a=2*math.sqrt(coefficient);bs=[]
    for t in (.0625,.125):
        y=yend+direction*t*h;offset=math.sqrt(coefficient*t)
        xs=[newton(lambda x:values(x,y)[0],xend+sign*offset,fprime=lambda x:values(x,y)[1],tol=h*1e-11,maxiter=30) for sign in (-1,1)]
        if xs[1]<=xs[0]:raise ValueError('lost turn pair')
        width=xs[1]-xs[0];bs.append((width/math.sqrt(t)-a)/t)
    b=2*bs[0]-bs[1]
    residual=-h*(a*float(mp.zeta(-.5,eta))+b*float(mp.zeta(-1.5,eta)))
    return residual,dict(eta=eta,x=xend,y=yend,a=a,b=b)

def estimate(r,events):
    rows,before,after=graph(events);total=0.;details=[]
    def process(nodes,before,after,sign,parent_check=False):
        nonlocal total
        for i,e in enumerate(nodes):
            for direction,opposite in ((1,before),(-1,after)):
                if opposite[i]:continue
                if parent_check and not any(events[p]['lo']<=e['lo'] and events[p]['hi']>=e['hi'] for p in rows.get(e['iy']-direction,[])):continue
                record=dict(direction=direction,iy=e['iy'],lo=e['lo'],hi=e['hi'],sign=sign)
                try:
                    links=after if direction==1 else before;seq=[i]
                    while len(seq)<4 and len(links[seq[-1]])==1 and len(opposite[links[seq[-1]][0]])==1:seq.append(links[seq[-1]][0])
                    fitted=singular_residual([nodes[j] for j in seq]) if len(seq)==4 else None
                    if fitted is not None:
                        es=[nodes[j] for j in seq];h=es[0]['cell_spacing'];widths=np.array([e['midpoint_area']/h for e in es]);uncertainties=np.array([h*(e['left_bracket_upper']-e['left_bracket_lower']+e['right_bracket_upper']-e['right_bracket_lower']) for e in es])
                        mismatch=abs(np.array([1,-3,3,-1])@(widths**2));noise=float(np.array([1,3,3,1])@(2*widths*uncertainties+uncertainties**2))
                        if mismatch>noise:fitted=None
                    if fitted is not None:
                        residual=float(fitted)+sum((nodes[j]['outer_weight']-1)*nodes[j]['midpoint_area'] for j in seq[:2]);info=dict(method='sample_model')
                    else:
                        residual,info=local_turn(r,e,direction,sign);info['method']='local_turn'
                    total+=sign*residual;record.update(status='resolved',residual=sign*residual,**info)
                except (ValueError,RuntimeError,ZeroDivisionError) as exc:record.update(status='unresolved',reason=str(exc))
                details.append(record)
    process(events,before,after,1)
    gaps=[]
    for iy,indices in rows.items():
        es=sorted([events[i] for i in indices],key=lambda e:e['lo'])
        for l,u in zip(es,es[1:]):
            h=l['cell_spacing'];width=(u['lo']-u['left_fraction']-l['hi']-l['right_fraction'])*h
            if width>0:gaps.append(dict(iy=iy,lo=l['hi'],hi=u['lo'],cell_spacing=h,midpoint_area=width*h,outer_weight=1,left_bracket_lower=l['right_bracket_lower'],left_bracket_upper=l['right_bracket_upper'],right_bracket_lower=u['left_bracket_lower'],right_bracket_upper=u['left_bracket_upper'],left_fraction=-l['right_fraction'],right_fraction=-u['left_fraction']))
    gr,gb,ga=graph(gaps)
    gb=[[] for _ in gaps];ga=[[] for _ in gaps]
    for i,e in enumerate(gaps):
        for j in gr.get(e['iy']+1,[]):
            f=gaps[j]
            if e['lo']-e['left_fraction']<f['hi']+f['right_fraction'] and f['lo']-f['left_fraction']<e['hi']+e['right_fraction']:ga[i].append(j);gb[j].append(i)
    process(gaps,gb,ga,-1,True)
    # Exact already-applied Bennett weight adjustment, counted once per row.
    total-=sum((e['outer_weight']-1)*e['midpoint_area'] for e in events)
    return total,details

def main():
    base=Path('tests/diagnostics/results/recal2026');rows=[]
    for name in ('cartesian-residual-diagnostic-20261013-v2','cartesian-endpoint-holdout-20261013-v1'):
        for item in json.loads((base/name/'traces.json').read_text()):
            r=item['input']
            if r['c']!=0:continue
            candidate,details=estimate(r,item['events']);correction=candidate/(math.pi*r['rho']**2);value=r['magnification']+correction
            rows.append(dict(input=r,details=details,correction=correction,corrected_value=value,corrected_error=abs(value-r['reference'])))
    stats=[]
    for n in (16,64):
        group=[r for r in rows if r['input']['nbin']==n];ratios=[r['corrected_error']/r['input']['absolute_error'] for r in group]
        stats.append(dict(nbin=n,cases=len(group),improved=int(sum(v<1 for v in ratios)),median_ratio=float(np.median(ratios)),worst_ratio=float(max(ratios)),unresolved=sum(d['status']=='unresolved' for r in group for d in r['details'])))
    out=base/'hybrid-height-residual-20261013-v1';out.mkdir(exist_ok=False);(out/'summary.json').write_text(json.dumps(dict(rows=rows,stats=stats,scope='Direct local g=g_x=0 reference experiment; no complete critical-height coverage guarantee'),indent=2,default=lambda v:v.item())+'\n');print(stats)
if __name__=='__main__':main()
