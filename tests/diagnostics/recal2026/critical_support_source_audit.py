"""Continuous critical support certificate and same-geometry cache costs."""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
import mpmath as mp
from .probe_build import activate

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False);native=activate()._lcbinint;mp.mp.dps=70
    from .geometry import caustic_branches
    from .probe_corpus import _branch_extent
    rows=[];violations=[]
    for s,q,factor in [(1.3,1e-4,1.),(1.1,1e-5,.3),(.6,.3,.25),(1.,1.,.3),(2.,.1,.25),(.7071067811865476,1.,.3),(2.,1.,.3)]:
        branch=max(caustic_branches(s,q),key=_branch_extent);extent=_branch_extent(branch);centre=branch.mean(axis=0);rho=extent*factor
        for repeat in range(2):
            for k,x in enumerate(np.linspace(centre[0]-.75*extent,centre[0]+.75*extent,8)):
                y=float(centre[1]+.12*rho)
                start=time.perf_counter();proof=dict(native._binary_critical_support_certificate(s,1/q,float(x),y,rho));elapsed=time.perf_counter()-start
                centre_start=time.perf_counter();centre_verified=native._binary_centre_seed_certificate(s,1/q,float(x),y,rho);centre_seconds=time.perf_counter()-centre_start
                ms,mq,mx,my,mrho=map(mp.mpf,(s,1/q,float(x),y,rho));qr=min(mq,1/mq);m1=1/(1+qr);m2=qr*m1;a=ms if mq>=1 else -ms
                for j,w in enumerate(proof['witnesses']):
                    z=mp.mpc(w[0],w[1]);f=z-m1/(mp.conj(z)-a)-m2/mp.conj(z)-a*m1
                    if abs(f-(mx+1j*my))>=mrho:violations.append(dict(s=s,q=q,k=k,j=j))
                rows.append(dict(centre_verified=centre_verified,centre_seconds=centre_seconds,repeat=repeat,s=s,q=q,x=float(x),y=y,rho=rho,seconds=elapsed,proof=proof))
        print(s,q,'resolved',sum(r['proof']['resolved'] for r in rows[-8:]),'seconds',sum(r['seconds'] for r in rows[-8:]),'witnesses',[len(r['proof']['witnesses']) for r in rows[-8:]],flush=True)
    result=dict(rows=rows,witness_violations=violations,native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),scope='continuous critical support only; centre-image and discrete-grid acceptance separate')
    (args.output/'audit.json').write_text(json.dumps(result,indent=2))
    if violations:raise RuntimeError('outside witness')

if __name__=='__main__':main()
