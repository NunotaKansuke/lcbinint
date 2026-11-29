"""Independent closed-form equal-mass quartic and source-limb contact audit."""
import argparse, hashlib, json, math, time
from pathlib import Path
import mpmath as mp
from .probe_build import activate

def roots_equal_mass(s, phase):
    a=mp.mpf(s);w=mp.exp(1j*phase);c=a*a/4
    b=2*w*c+1;delta=mp.sqrt(b*b-4*w*(w*c*c-c))
    values=[(b+delta)/(2*w),(b-delta)/(2*w)]
    return [a/2+sign*mp.sqrt(u) for u in values for sign in (-1,1)]

def mapped(z,s):
    a=mp.mpf(s)
    return z-mp.mpf('.5')/(mp.conj(z)-a)-mp.mpf('.5')/mp.conj(z)-a/2

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    native=activate()._lcbinint;mp.mp.dps=80;rows=[];failures=[];checks=0
    for s,centre in ((math.sqrt(.5),.5),(2.,0.)):
        for bins in (64,256,1024,4096):
            origin=int(centre*bins)
            for delta in range(-2,3):
                index=(origin+delta)%bins
                proposed=native._binary_critical_phase_proposals(s,1.,2*math.pi*index/bins)
                clusters=list(native._binary_critical_cluster_enclosure(s,1.,index,bins,proposed))
                rows.append(dict(s=s,index=index,bins=bins,clusters=[dict(c) for c in clusters]))
                if not clusters:continue
                for fraction in map(mp.mpf,('0','.125','.25','.5','.75','.875','1')):
                    points=roots_equal_mass(s,2*mp.pi*(index+fraction)/bins)
                    counts=[0]*len(clusters)
                    for z in points:
                        containing=[j for j,c in enumerate(clusters) if abs(z-mp.mpc(*c['centre']))<mp.mpf(c['radius'])]
                        checks+=1
                        if len(containing)!=1:failures.append(dict(kind='disk',s=s,bins=bins,index=index,fraction=str(fraction)));continue
                        j=containing[0];counts[j]+=1;f=mapped(z,s);c=clusters[j]
                        if not(c['source_lower'][0]<=f.real<=c['source_upper'][0] and c['source_lower'][1]<=f.imag<=c['source_upper'][1]):failures.append(dict(kind='map',s=s,bins=bins,index=index,fraction=str(fraction)))
                    if counts!=[c['roots'] for c in clusters]:failures.append(dict(kind='count',s=s,bins=bins,index=index,fraction=str(fraction),counts=counts))
    contacts=[];s=1.;phi=mp.pi/3;normal=1j*mp.exp(-.5j*phi);rho=1e-3
    for j,z in enumerate(roots_equal_mass(s,phi)):
        c=mapped(z,s)
        for sign in (-1,1):
            source=c+sign*mp.mpf(rho)*normal
            x,y=float(source.real),float(source.imag)
            start=time.perf_counter();proof=dict(native._binary_critical_support_certificate(s,1.,x,y,rho));elapsed=time.perf_counter()-start
            contacts.append(dict(root=j,sign=sign,x=x,y=y,rho=rho,seconds=elapsed,proof=proof))
    result=dict(decimal_precision=80,cluster_cases=len(rows),accepted_cluster_cases=sum(bool(r['clusters']) for r in rows),root_checks=checks,failures=failures,rows=rows,contacts=contacts,native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),scope='Independent numerical checks supplement the interval/Rouche proof; rounded near-contact inputs may remain unresolved')
    (a.output/'audit.json').write_text(json.dumps(result,indent=2));print({k:result[k] for k in ('accepted_cluster_cases','root_checks','failures')},'contacts resolved',sum(c['proof']['resolved'] for c in contacts),flush=True)
    if failures:raise RuntimeError('certified cluster failed independent audit')

if __name__=='__main__':main()
