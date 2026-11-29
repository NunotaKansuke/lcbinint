"""70-digit checks of critical-trajectory bounds and rounded-geometry counts."""
import argparse, hashlib, json, math, time
from pathlib import Path
import numpy as np
import mpmath as mp
from .probe_build import activate

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    lc=activate();native=lc._lcbinint;mp.mp.dps=70
    from .geometry import caustic_branches
    from .probe_corpus import _branch_extent
    curve_checks=0;violations=[];count_rows=[];tube_rows=[];rng=np.random.default_rng(20261012)
    geometries=[(1.3,1e-4,1.),(1.1,1e-5,.3),(.6,.3,.25),(1.,1.,.3),(2.,.1,.25),(math.sqrt(.5),1.,.3),(2.,1.,.3)]
    for s,q,factor in geometries:
        branch=max(caustic_branches(s,q),key=_branch_extent);extent=_branch_extent(branch);centre=branch.mean(axis=0);rho=extent*factor;qi=1/q
        for x in np.linspace(centre[0]-.75*extent,centre[0]+.75*extent,8):native._binary_critical_support_certificate(s,qi,float(x),float(centre[1]+.12*rho),rho)
        tubes=[dict(t) for t in native._binary_critical_support_geometry_tubes(s,qi)]
        q_exact=1/mp.mpf(qi);m1=1/(1+q_exact);m2=q_exact*m1;am=mp.mpf(s)
        def kap(z):return m1/(z-am)**2+m2/z**2
        def mapped(z):return z-m1/(mp.conj(z)-am)-m2/mp.conj(z)-am*m1
        for t in tubes:
            z0=mp.mpc(*t['centre'])
            for fraction in map(mp.mpf,('.125','.5','1')):
                phase=2*mp.pi*(t['index']+fraction)/t['bins'];w=mp.exp(1j*phase)
                z=mp.findroot(lambda zz:kap(zz)-w,z0,solver='newton',df=lambda zz:-2*m1/(zz-am)**3-2*m2/zz**3,tol=mp.mpf('1e-58'))
                f=mapped(z);curve_checks+=1
                if not(abs(z-z0)<t['radius'] and t['source_lower'][0]<=f.real<=t['source_upper'][0] and t['source_lower'][1]<=f.imag<=t['source_upper'][1]):violations.append(dict(kind='trajectory',s=s,q=q,tube=t,fraction=str(fraction),root=str(z),mapped=str(f)))
        tube_rows.append(dict(s=s,q=qi,tubes=tubes))
        for input_q in (q,1/q):
            for x,y in [(float(x),float(y)) for x,y in rng.uniform(-2.5,2.5,(64,2))]+[(float(x),0.) for x in np.linspace(-2.5,2.5,17)]:
                count=native._binary_rounded_geometry_count(s,input_q,x,y)
                images=lc._binary_images(s,input_q,x,y)
                count_rows.append(dict(s=s,q=input_q,x=x,y=y,count=count,root_count=len(images)))
                if count>=0 and count!=len(images):violations.append(dict(kind='count',s=s,q=input_q,x=x,y=y,count=count,root_count=len(images)))
        print(s,q,'tubes',len(tubes),'checks',curve_checks,flush=True)
    result=dict(decimal_precision=70,curve_checks=curve_checks,violations=violations,tube_rows=tube_rows,count_rows=count_rows,count_cases=len(count_rows),count_resolved=sum(r['count']>=0 for r in count_rows),native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),scope='Independent spot checks supplement mathematical inclusion proofs; reference root counts are numerical, not a separate theorem')
    (a.output/'audit.json').write_text(json.dumps(result,indent=2));print('violations',len(violations),flush=True)
    if violations:raise RuntimeError('certificate audit failed')

if __name__=='__main__':main()
