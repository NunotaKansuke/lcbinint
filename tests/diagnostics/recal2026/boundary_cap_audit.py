"""Clipped endpoint preimage areas: independent sextic intersections and quadrature."""
import hashlib,json,time
from pathlib import Path
import mpmath as mp
import numpy as np
from numpy.polynomial import Polynomial as P
from .probe_build import activate


def main():
    native=activate()._lcbinint;mp.mp.dps=60
    out=Path('tests/diagnostics/results/recal2026/boundary-cap-20261013-v3');out.mkdir(exist_ok=False)
    inputs=json.loads(Path('tests/diagnostics/results/recal2026/boundary-strip-20261012-v6/summary.json').read_text())
    selected=[r for r in inputs['rows'] if r['outer_weight']!=1]
    results=[];violations=0
    for index,r in enumerate(selected):
        s,q=r['s'],r['q'];b=r['bounds'];xlo,xhi,ylo,yhi=b[0],b[3],b[4],b[5]
        qr=min(q,1/q);m1=1/(1+qr);m2=qr*m1;a=-abs(s) if q<1 else abs(s)
        ms,mq=mp.mpf(s),mp.mpf(q);mqr=min(mq,1/mq);mm1=1/(1+mqr);mm2=mqr*mm1;ma=-abs(ms) if mq<1 else abs(ms)
        def g(x,y):
            z=mp.mpc(x,y);f=z-mm1/(mp.conj(z)-ma)-mm2/mp.conj(z)-ma*mm1-mp.mpc(mp.mpf(.1),mp.mpf(.04))
            return abs(f)**2-mp.mpf(.12)**2
        def intersections(fixed,lo,hi,vertical):
            # Clear rational lens denominators to a real sextic. Local scaled
            # coordinates avoid catastrophic coefficients in narrow rows.
            mid=lo+(hi-lo)/2;scale=(hi-lo)/2
            z=P([complex(fixed,mid),complex(0,scale)]) if vertical else P([complex(mid,fixed),complex(scale,0)])
            zb=P(z.coef.conjugate());d=(zb-a)*zb
            f=(z-complex(a*m1+.1,.04))*d-m1*zb-m2*(zb-a)
            poly=f*P(f.coef.conjugate())-.12**2*d*P(d.coef.conjugate())
            roots=np.polynomial.polynomial.polyroots(poly.coef.real)
            found=[]
            for t in roots:
                if abs(t.imag)>1e-7 or not -1.000001<t.real<1.000001:continue
                seed=mp.mpf(mid)+mp.mpf(scale)*mp.mpf(float(t.real))
                fun=(lambda v:g(mp.mpf(fixed),v)) if vertical else (lambda v:g(v,mp.mpf(fixed)))
                root=mp.findroot(fun,(seed,seed+mp.mpf(scale)*mp.mpf('1e-7')),tol=mp.mpf('1e-52'),maxsteps=40)
                assert abs(fun(root))<mp.mpf('1e-45')
                if mp.mpf(lo)<root<mp.mpf(hi) and all(abs(root-v)>mp.mpf('1e-35') for v in found):found.append(root)
            return sorted(found)
        cuts=sorted(set([mp.mpf(xlo),mp.mpf(xhi)]+intersections(ylo,xlo,xhi,False)+intersections(yhi,xlo,xhi,False)))
        def height(x):
            ys=[mp.mpf(ylo)]+intersections(float(x),ylo,yhi,True)+[mp.mpf(yhi)]
            # The x fed to the independent root solver is exact binary64.
            return sum((v-u) for u,v in zip(ys,ys[1:]) if g(mp.mpf(float(x)),(u+v)/2)<0)
        refs=[]
        for order in (16,32,64):
            nodes,weights=np.polynomial.legendre.leggauss(order);area=mp.mpf(0)
            for lo,hi in zip(cuts,cuts[1:]):
                mid=(lo+hi)/2;half=(hi-lo)/2
                area+=half*sum(mp.mpf(float(w))*height(mid+half*mp.mpf(float(x))) for x,w in zip(nodes,weights))
            refs.append(area)
        uncertainty=max(abs(refs[2]-refs[1]),abs(refs[1]-refs[0]))
        variants=[]
        for budget in (8,32,128):
            start=time.perf_counter();p=dict(native._binary_boundary_cap(s,q,.1,.04,.12,xlo,xhi,ylo,yhi,budget));elapsed=time.perf_counter()-start
            valid=p['bounded'] and mp.mpf(p['area_lower'])<=refs[2]-uncertainty and refs[2]+uncertainty<=mp.mpf(p['area_upper'])
            violations+=not valid
            error=float(np.nextafter(max(abs(r['row_corrected_area']-p['area_lower']),abs(r['row_corrected_area']-p['area_upper'])),np.inf))
            error_valid=abs(mp.mpf(r['row_corrected_area'])-refs[2])+uncertainty<=mp.mpf(error)
            violations+=not error_valid
            variants.append(dict(budget=budget,proof=p,seconds=elapsed,area_check=bool(valid),corrected_error_upper=error,corrected_error_check=bool(error_valid)))
        results.append(dict(s=s,q=q,nbin=r['nbin'],bounds=[xlo,xhi,ylo,yhi],reference_area=float(refs[2]),reference_changes=[float(abs(refs[1]-refs[0])),float(abs(refs[2]-refs[1]))],row_corrected_area=r['row_corrected_area'],variants=variants))
        print('endpoint',index+1,'/',len(selected),'checked',flush=True)
    summary=dict(cases=len(results),violations=violations,rows=results,native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),scope='uniform source preimage area within supplied rectangles; no completeness or global flux gate')
    for budget in (8,32,128):
        j=(8,32,128).index(budget)
        print('budget',budget,'seconds',sum(r['variants'][j]['seconds'] for r in results),'mean relative gap',np.mean([(r['variants'][j]['proof']['area_upper']-r['variants'][j]['proof']['area_lower'])/r['reference_area'] for r in results]),flush=True)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    if violations:raise RuntimeError(f'{violations} endpoint enclosure violations')

if __name__=='__main__':main()
