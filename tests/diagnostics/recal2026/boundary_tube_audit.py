"""Bounded independent audit of a local uniform-brightness boundary graph."""
import hashlib,json,os
from pathlib import Path
import mpmath as mp
from .probe_build import activate

def main():
    lc=activate();native=lc._lcbinint;mp.mp.dps=60
    root=Path('tests/diagnostics/results/recal2026')
    out=root/'boundary-tube-20261012-v1';out.mkdir(exist_ok=False)
    source=json.loads((root/'boundary-enclosure-20261012-v1/summary.json').read_text())['rows']
    candidates=source[::max(1,len(source)//64)][:64];rows=[];violations=0
    nodes={n:mp.gauss_quadrature(n,'legendre') for n in (8,16)}
    for entry in candidates:
        s,q=entry['s'],entry['q'];xl,xh=sorted((entry['inside'],entry['outside']));yc=entry['y']
        for fraction in (.25,.05,.01):
            h=(xh-xl)*fraction;yl,yh=yc-h/2,yc+h/2
            proof=dict(native._binary_boundary_tube(s,q,.1,.04,.12,xl,xh,yl,yh))
            item=dict(s=s,q=q,xlo=xl,xhi=xh,ylo=yl,yhi=yh,proof=proof)
            if proof['resolved']:
                ms,mq,sx,sy,rho=map(mp.mpf,(s,q,.1,.04,.12));qr=min(mq,1/mq)
                m1=1/(1+qr);m2=qr*m1;a=-abs(ms) if mq<1 else abs(ms)
                def g(x,y):
                    z=mp.mpc(x,y);f=z-m1/(mp.conj(z)-a)-m2/mp.conj(z)-a*m1-mp.mpc(sx,sy)
                    return abs(f)**2-rho**2
                lo,hi,y0,y1=map(mp.mpf,(xl,xh,yl,yh));mid=(y0+y1)/2;half=(y1-y0)/2
                def boundary(y):
                    x=mp.findroot(lambda t:g(t,y),(lo,hi),tol=mp.mpf('1e-50'),maxsteps=40)
                    assert lo<x<hi
                    return x
                checks=[]
                for j in range(5):
                    y=y0+(y1-y0)*j/4;x=boundary(y)
                    gx=mp.diff(g,(x,y),(1,0));gy=mp.diff(g,(x,y),(0,1));slope=-gy/gx
                    gxx=mp.diff(g,(x,y),(2,0));gxy=mp.diff(g,(x,y),(1,1));gyy=mp.diff(g,(x,y),(0,2))
                    curvature=-(gyy+2*gxy*slope+gxx*slope**2)/gx
                    valid=mp.mpf(proof['slope_lower'])<=slope<=mp.mpf(proof['slope_upper']) and mp.mpf(proof['curvature_lower'])<=curvature<=mp.mpf(proof['curvature_upper'])
                    checks.append(bool(valid));violations+=not valid
                integrals=[]
                for n in (8,16):
                    xs,ws=nodes[n];integrals.append(half*sum(ws[j]*boundary(mid+half*xs[j]) for j in range(n)))
                error=abs(integrals[1]-(y1-y0)*boundary(mid));change=abs(integrals[1]-integrals[0])
                valid=error+change<=mp.mpf(proof['midpoint_area_error_upper'])
                violations+=not valid
                item.update(derivative_checks=checks,midpoint_area_error=float(error),reference_quadrature_change=float(change),area_check=bool(valid))
            rows.append(item)
    result=dict(cases=len(rows),resolved=sum(r['proof']['resolved'] for r in rows),violations=violations,rows=rows,native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),scope='local uniform boundary graph only; sampled derivatives and independent quadrature audit; no global acceptance')
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print({k:v for k,v in result.items() if k!='rows'},flush=True)
    if violations:raise RuntimeError('local boundary tube audit failed')

if __name__=='__main__':main()
