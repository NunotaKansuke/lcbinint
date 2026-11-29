"""Independent per-row geometry decomposition of residual-model failures."""
import json,math
from pathlib import Path
import numpy as np
from numpy.polynomial import Polynomial as P
from scipy.optimize import newton


def interval_width(r,e,xlo,xhi):
    h=e['cell_spacing'];y=h*e['iy'];s=r['s'];m1=1/(1+r['q']);m2=r['q']*m1;rho=r['rho'];source=complex(r['x'],r['y'])
    def g(x):
        z=complex(x,y);f=z-m1/(z.conjugate()-s)-m2/z.conjugate()-s*m1-source
        return abs(f)**2-rho*rho
    def derivative(x):
        z=complex(x,y);f=z-m1/(z.conjugate()-s)-m2/z.conjugate()-s*m1-source;k=m1/(z-s)**2+m2/z**2
        return 2*(f.conjugate()*(1+k.conjugate())).real
    mid=(xlo+xhi)/2;half=(xhi-xlo)/2;z=P([complex(mid,y),half]);zb=P(z.coef.conjugate());d=(zb-s)*zb
    f=(z-complex(s*m1+r['x'],r['y']))*d-m1*zb-m2*(zb-s)
    polynomial=(f*P(f.coef.conjugate())-rho*rho*d*P(d.coef.conjugate())).coef.real
    found=[]
    for t in np.polynomial.polynomial.polyroots(polynomial):
        if abs(t.imag)>1e-7 or not -1.00001<t.real<1.00001:continue
        seed=mid+half*t.real
        x=newton(g,seed,fprime=derivative,tol=max(h*1e-11,1e-14),maxiter=40)
        if xlo<x<xhi and all(abs(x-v)>h*1e-8 for v in found):found.append(float(x))
    cuts=[xlo]+sorted(found)+[xhi];intervals=[(a,b) for a,b in zip(cuts,cuts[1:]) if g((a+b)/2)<0]
    return sum(b-a for a,b in intervals),intervals


def main():
    base=Path('tests/diagnostics/results/recal2026');outputs=[]
    for traces_name,summary_name in [('cartesian-residual-diagnostic-20261013-v2','endpoint-total-residual-20261013-v2'),('cartesian-endpoint-holdout-20261013-v1','endpoint-total-holdout-20261013-v2')]:
        traces=json.loads((base/traces_name/'traces.json').read_text());summary=json.loads((base/summary_name/'summary.json').read_text())
        selected=[row for row in summary['rows'] if row['corrected_error']>row['input']['absolute_error']]
        for result in selected:
            r=result['input'];trace=next(t for t in traces if t['input']['key']==r['key']);row_map={}
            for e in trace['events']:row_map.setdefault(e['iy'],[]).append(e)
            correction=0.;details=[]
            for es in row_map.values():
                es=sorted(es,key=lambda e:e['lo'])
                for j,e in enumerate(es):
                    h=e['cell_spacing'];lo=(e['lo']-1.5)*h;hi=(e['hi']+1.5)*h
                    if j:lo=max(lo,.5*(es[j-1]['hi']+e['lo'])*h)
                    if j+1<len(es):hi=min(hi,.5*(e['hi']+es[j+1]['lo'])*h)
                    width,intervals=interval_width(r,e,lo,hi);defect=width*h-e['midpoint_area'];correction+=defect*e['outer_weight']
                    if len(intervals)!=1 or abs(defect)>h*h*1e-6:details.append(dict(iy=e['iy'],lo=e['lo'],hi=e['hi'],subintervals=intervals,area_defect=defect,existing_area=e['midpoint_area']))
            flux=math.pi*r['rho']**2;value=r['magnification']+correction/flux;value2=value+result['correction']
            outputs.append(dict(input=r,horizontal_correction=correction/flux,original_error=r['absolute_error'],horizontal_exact_error=abs(value-r['reference']),both_error=abs(value2-r['reference']),existing_residual_candidate=result['correction'],rows_with_geometry_defects=details))
    out=base/'row-geometry-cause-20261013-v1';out.mkdir(exist_ok=False);(out/'summary.json').write_text(json.dumps(dict(rows=outputs,scope='Independent sextic horizontal slice audit; local expanded run windows; not complete image coverage'),indent=2)+'\n')
    for r in outputs:print(r['input']['key'],'row defects',len(r['rows_with_geometry_defects']),'horizontal correction',r['horizontal_correction'],'old',r['original_error'],'both',r['both_error'])

if __name__=='__main__':main()
