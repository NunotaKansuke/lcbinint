"""Local contour integral in x for turns hidden between two sampled rows."""
import json,math
from pathlib import Path
import numpy as np
from scipy.optimize import newton
from .critical_height_residual_audit import graph


def patch(r,low,high,order):
    h=low['cell_spacing'];ya=low['iy']*h;yb=high['iy']*h;s=r['s'];m1=1/(1+r['q']);m2=r['q']*m1;zs=complex(r['x'],r['y']);rho2=r['rho']**2
    def values(x,y):
        z=complex(x,y);f=z-m1/(z.conjugate()-s)-m2/z.conjugate()-s*m1-zs;k=m1/(z-s)**2+m2/z**2
        return abs(f)**2-rho2,2*(f.conjugate()*(1+k.conjugate())).real,2*(f.conjugate()*1j*(1-k.conjugate())).real
    nodes,weights=np.polynomial.legendre.leggauss(order);integrals=[];slopes=[];queries=0;hidden_turn=False
    for side in ('left','right'):
        xa=(low['lo']-low['left_fraction'])*h if side=='left' else (low['hi']+low['right_fraction'])*h
        xb=(high['lo']-high['left_fraction'])*h if side=='left' else (high['hi']+high['right_fraction'])*h
        for x,y in ((xa,ya),(xb,yb)):
            g,gx,gy=values(x,y);slopes.append(-gy/gx)
        if abs(xb-xa)>h:
            def y_at(x):
                nonlocal queries,hidden_turn
                guess=ya+(yb-ya)*(x-xa)/(xb-xa)
                def fun(y):
                    nonlocal queries
                    queries+=1;return values(x,y)[0]
                y=newton(fun,guess,fprime=lambda y:values(x,y)[2],tol=h*1e-11,maxiter=30)
                if abs(y-.5*(ya+yb))>3*h:raise ValueError('boundary branch left patch')
                if values(x,y)[1]*values(xa,ya)[1]<0:hidden_turn=True
                return y
            integral_y=.5*(xb-xa)*sum(w*y_at(.5*(xa+xb)+.5*(xb-xa)*t) for t,w in zip(nodes,weights))
            integrals.append(xb*yb-xa*ya-integral_y)
        else:
            def x_at(y):
                nonlocal queries
                guess=xa+(xb-xa)*(y-ya)/(yb-ya)
                def fun(x):
                    nonlocal queries
                    queries+=1;return values(x,y)[0]
                return newton(fun,guess,fprime=lambda x:values(x,y)[1],tol=h*1e-11,maxiter=30)
            integrals.append(.5*h*sum(w*x_at(.5*(ya+yb)+.5*h*t) for t,w in zip(nodes,weights)))
    area=integrals[1]-integrals[0];trap=.5*(low['midpoint_area']+high['midpoint_area'])
    derivative_a=slopes[2]-slopes[0];derivative_b=slopes[3]-slopes[1]
    return dict(hidden_turn=hidden_turn,area=area,trapezoid=trap,local_residual=area-trap,tail=h*h*(derivative_b-derivative_a)/12,queries=queries)

def select_patch(events):
    rows,b,a=graph(events);best=None
    for i,e in enumerate(events):
        if len(a[i])!=1:continue
        j=a[i][0]
        if len(b[j])!=1:continue
        regular=True
        for node in (i,j):
            for links in (a,b):
                current=node
                for step in range(2):
                    if len(a[current])!=1 or len(b[current])!=1:regular=False;break
                    current=links[current][0]
        if not regular:continue
        f=events[j];move=max(abs(e['lo']-f['lo']),abs(e['hi']-f['hi']));width=min(e['hi']-e['lo']+1,f['hi']-f['lo']+1);score=move/width
        if score>.5 and (best is None or score>best[0]):best=(score,i,j)
    return best

def main():
    base=Path('tests/diagnostics/results/recal2026');native=json.loads((base/'native-global-residual-20261013-v2/summary.json').read_text());results=[]
    for name in ('cartesian-root-polish-20261013-v1','cartesian-root-polish-holdout-20261013-v1'):
        for item in json.loads((base/name/'traces.json').read_text()):
            r=item['input'];model=next((v for v in native['rows'] if v['input']['key']==r['key'] and v['corrected_error']>=v['baseline_error']),None)
            if model is None:continue
            es=item['events'];rows,b,a=graph(es);pairs=[]
            for i,e in enumerate(es):
                if len(a[i])!=1:continue
                j=a[i][0]
                if len(b[j])!=1:continue
                regular=True
                for node in (i,j):
                    for links in (a,b):
                        current=node
                        for step in range(2):
                            if len(a[current])!=1 or len(b[current])!=1:regular=False;break
                            current=links[current][0]
                if not regular:continue
                f=es[j];move=max(abs(e['lo']-f['lo']),abs(e['hi']-f['hi']));width=min(e['hi']-e['lo']+1,f['hi']-f['lo']+1)
                pairs.append((move/width,i,j))
            score,i,j=max(pairs);p8=patch(r,es[i],es[j],8);p16=patch(r,es[i],es[j],16)
            value=model['baseline']+(model['candidate']['signed_area_residual']+p16['local_residual']+p16['tail'])/(math.pi*r['rho']**2)
            record=dict(input=r,rows=[es[i]['iy'],es[j]['iy']],score=score,order8=p8,order16=p16,baseline_error=model['baseline_error'],corrected_error=abs(value-r['reference']),consistency=abs(p8['area']-p16['area'])/(math.pi*r['rho']**2));results.append(record);print(record)
    out=base/'rotated-boundary-patch-20261013-v2';out.mkdir(exist_ok=False);(out/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()
