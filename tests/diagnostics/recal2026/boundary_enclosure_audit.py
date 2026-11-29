"""Bounded, independent high precision audit of local limb enclosures."""
import hashlib,json,time,os
from pathlib import Path
import numpy as np
import mpmath as mp
from .probe_build import activate

def main():
    os.environ['LCBININT_BOUNDARY_DIAGNOSTICS']='1'
    os.environ['LCBININT_DIAGNOSTIC_DISABLE_COMPONENT_REFINEMENT']='1'
    os.environ['LCBININT_REPRESENTATIVE_PROBES']='critical-seeds'
    lc=activate();native=lc._lcbinint
    mp.mp.dps=70
    output=Path('tests/diagnostics/results/recal2026/boundary-enclosure-20261012-v1')
    rows=[]; violations=0; elapsed=0.
    segments=[]
    for s,q in [(1.3,1e4),(1.1,1e5),(.6,1/.3),(1.,1.),(2.,10.)]:
        sx,sy,rho=.1,.04,.12
        ratio=min(q,1/q); m1=1/(1+ratio);m2=ratio*m1;a=s if q>=1 else -s
        x=np.arange(-3.,3.0001,.005)
        for y in np.arange(-1.5,1.5001,.03):
            z=x+1j*y
            with np.errstate(divide='ignore',invalid='ignore'):
                f=z-m1/(z.conjugate()-a)-m2/z.conjugate()-a*m1-(sx+1j*sy)
                g=abs(f)**2-rho**2
            for j in np.flatnonzero((g[:-1]<0)!=(g[1:]<0)):
                inside,outside=(j,j+1) if g[j]<0 else (j+1,j)
                if not np.isfinite(g[[inside,outside]]).all():continue
                proposal=float(-g[inside]/(g[outside]-g[inside]))
                segments.append((s,q,sx,sy,rho,float(x[inside]),float(x[outside]),float(y),proposal,'scan'))
    for s,q in [(1.3,1e4),(1.1,1e5),(.6,1/.3),(1.,1.),(2.,10.)]:
        sx,sy,rho=.1,.04,.12
        trace=native.binary_cartesian_trace(sx,sy,s=s,q=q,rho=rho,source_bins=16)
        if not trace['complete']:raise RuntimeError('truncated fill trace')
        for event in trace['boundary_diagnostics']:
            h=event['cell_spacing'];yy=event['iy']*h
            for ix,ox,key in [(event['lo'],event['lo']-1,'left_fraction'),(event['hi'],event['hi']+1,'right_fraction')]:
                segments.append((s,q,sx,sy,rho,ix*h,ox*h,yy,event[key],'fill'))
    for s,q,sx,sy,rho,xi,xo,y,proposal,origin in segments:
                start=time.perf_counter()
                proof=native._binary_boundary_enclosure(s,q,sx,sy,rho,xi,xo,y,proposal)
                elapsed+=time.perf_counter()-start
                row=dict(s=s,q=q,y=float(y),inside=xi,outside=xo,origin=origin,proof=dict(proof))
                if proof['resolved']:
                    ms,mq,mx,my,mr,mi,mo,yy=map(mp.mpf,(s,q,sx,sy,rho,xi,xo,float(y)))
                    qr=min(mq,1/mq);mm1=1/(1+qr);mm2=qr*mm1;aa=ms if mq>=1 else -ms
                    def residual(t):
                        zz=mi+t*(mo-mi)+1j*yy
                        ff=zz-mm1/(mp.conj(zz)-aa)-mm2/mp.conj(zz)-aa*mm1-(mx+1j*my)
                        return abs(ff)**2-mr**2
                    lo,hi=mp.mpf(proof['lower']),mp.mpf(proof['upper'])
                    valid=residual(lo)<=0 and residual(hi)>=0
                    row['independent_sign_check']=bool(valid)
                    violations+=not valid
                rows.append(row)
    summary=dict(segments=len(rows),resolved=sum(r['proof']['resolved'] for r in rows),violations=violations,
                 enclosure_seconds=elapsed,rows=rows,status='LOCAL_BOUNDARY_ONLY; total area uncertified',
                 native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest())
    (output/'summary.json').write_text(json.dumps(summary,indent=2))
    print({k:v for k,v in summary.items() if k!='rows'},flush=True)
    if violations:raise RuntimeError('independent enclosure violation')

if __name__=='__main__':main()
