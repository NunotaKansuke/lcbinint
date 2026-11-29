"""Independent high-precision image-boundary Green integral for uniform sources.

Native images are Newton proposals only. Each boundary source gets a separately
constructed quintic, high-precision polishing, deflation and a completeness check.
The bounded Gauss sequence is retained even when it fails to converge.
"""
import csv,json,math,multiprocessing as mp,os,time
from pathlib import Path
from polar_local_adaptive_check import ROOT,load_native
OUT=ROOT/'tests/diagnostics/results/recal2026/polar-geometry-rework'
def calculate(inp,queue):
    import mpmath as m
    import numpy as np
    m.mp.dps=50
    if inp.get('native_path'):
        import importlib.util
        spec=importlib.util.spec_from_file_location('_lcbinint',inp['native_path'])
        native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
    else:native=load_native()
    a=m.mpf(float(inp['s']));q=m.mpf(float(inp['q']));m1=1/(1+q);m2=q*m1
    rho=m.mpf(float(inp['rho']));center=m.mpc(float(inp['time']),abs(float(inp['y'])));shift=a*m1
    counts={};samples={};contacts=[m.mpf(t) for t in inp.get('critical_contact_angles',[])];max_residual=m.mpf(0);rejected_proposals=0
    def multiply(p,r):
        out=[m.mpc(0)]*(len(p)+len(r)-1)
        for i,x in enumerate(p):
            for j,y in enumerate(r):out[i+j]+=x*y
        return out
    def polynomial(source):
        w=source+shift;D=[m.mpc(0),-a,m.mpc(1)]
        H=[-m2*a,1-m.conj(w)*a,m.conj(w)];K=[H[i]-a*D[i] for i in range(3)]
        p=multiply([-w,1],multiply(H,K));r=multiply(D,[H[i]-m2*a*D[i] for i in range(3)])
        for i,x in enumerate(r):p[i]-=x
        while len(p)>1 and p[-1]==0:p.pop()
        return p
    def residual(z,source):
        return z-m1/(m.conj(z)-a)-m2/m.conj(z)-shift-source
    def refine(z,source):
        for i in range(64):
            f=residual(z,source)
            if abs(f)<m.mpf('1e-42'):return z
            g=m1/(m.conj(z)-a)**2+m2/m.conj(z)**2
            det=1-abs(g)**2;z-=(f-g*m.conj(f))/det
        raise RuntimeError('high-precision image Newton did not converge')
    def integrand(theta):
        nonlocal max_residual,rejected_proposals
        theta=m.mpf(theta);unit=m.exp(1j*theta);source=center+rho*unit;direction=1j*rho*unit
        roots=[]
        for p in native._binary_images(float(a),1/float(q),float(m.re(source)),float(m.im(source))):
            try:
                z=refine(m.mpc(p.x,p.y),source)
            except RuntimeError:
                # Native images are only proposals. Complete the independent
                # polynomial below instead of trusting a failed proposal or
                # aborting an otherwise solvable source-boundary evaluation.
                rejected_proposals+=1
                continue
            if all(abs(z-r)>m.mpf('1e-30') for r in roots):roots.append(z)
        coefficients=polynomial(source)
        for z in roots:
            degree=len(coefficients)-1;quotient=[m.mpc(0)]*degree;quotient[-1]=coefficients[-1]
            for k in range(degree-2,-1,-1):quotient[k]=coefficients[k+1]+z*quotient[k+1]
            remainder=coefficients[0]+z*quotient[0]
            if abs(remainder)>m.mpf('1e-32')*max(1,sum(abs(c) for c in coefficients)):
                raise RuntimeError('point quintic deflation residual')
            coefficients=quotient
        if len(coefficients)==3:
            c,b,d=coefficients;disc=m.sqrt(b*b-4*d*c)
            candidates=[(-b+disc)/(2*d),(-b-disc)/(2*d)]
        elif len(coefficients)==2:candidates=[-coefficients[0]/coefficients[1]]
        elif len(coefficients)==1:candidates=[]
        else:candidates=m.polyroots(list(reversed(coefficients)),maxsteps=1000,
                                    extraprec=80,error=False)
        for z in candidates:
            if abs(residual(z,source))<m.mpf('1e-30'):
                z=refine(z,source)
                if all(abs(z-r)>m.mpf('1e-30') for r in roots):roots.append(z)
        if len(roots) not in [3,5]:raise RuntimeError('physical point-image count is not 3 or 5')
        counts[len(roots)]=counts.get(len(roots),0)+1
        result=m.mpf(0)
        for z in roots:
            max_residual=max(max_residual,abs(residual(z,source)))
            g=m1/(m.conj(z)-a)**2+m2/m.conj(z)**2;det=1-abs(g)**2
            derivative=(direction-g*m.conj(direction))/det
            # Subtract a closed angular one-form about the primary pole.
            # The pole maps to infinity and lies outside every finite-source
            # image domain, so its total oriented winding is zero. This
            # removes cancellation between nearly unit-radius image loops.
            relative=z-a
            result+=(1 if det>0 else -1)*(abs(relative)**2-1)*m.im(derivative/relative)/2
        value=float(result/(m.pi*rho*rho));samples[float(theta)]=(value,list(roots));return value
    from scipy.integrate import quad,IntegrationWarning
    import warnings
    values=[];quadrature_epsabs=float(inp.get('quadrature_epsabs',1e-5))
    for tolerance in [1e-7,1e-9]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always',IntegrationWarning)
            if not values:
                points=sorted(set([j*math.pi/8 for j in range(1,16)]+[float(t) for t in contacts]))
                value,error=quad(integrand,0,2*math.pi,points=points,
                    epsabs=quadrature_epsabs,epsrel=tolerance,limit=200)
            else:
                ordered=sorted(samples.items())
                for (lo,(_,lr)),(hi,(_,hr)) in zip(ordered,ordered[1:]):
                    if len(lr)==len(hr):continue
                    if any(m.mpf(lo)<=t<=m.mpf(hi) for t in contacts):continue
                    roots=lr if len(lr)==5 else hr
                    pair=min(((z,w) for i,z in enumerate(roots) for w in roots[i+1:]),key=lambda pair:abs(pair[0]-pair[1]))
                    seed=(pair[0]+pair[1])/2
                    def equations(x,y,t):
                        z=m.mpc(x,y);f=residual(z,center+rho*m.exp(1j*t))
                        g=m1/(m.conj(z)-a)**2+m2/m.conj(z)**2
                        return m.re(f),m.im(f),1-abs(g)**2
                    critical=m.findroot(equations,(m.re(seed),m.im(seed),m.mpf((lo+hi)/2)),tol=m.mpf('1e-36'),maxsteps=60)
                    angle=critical[2]
                    if not m.mpf(lo)-m.mpf('1e-12')<angle<m.mpf(hi)+m.mpf('1e-12'):
                        raise RuntimeError('source-boundary contact escaped its observed bracket')
                    if all(abs(angle-old)>m.mpf('1e-25') for old in contacts):contacts.append(angle)
                edges=[m.mpf(0)]+sorted(contacts)+[2*m.pi]
                value=error=0.0
                for lo,hi in zip(edges,edges[1:]):
                    width=hi-lo
                    def transformed(t):
                        t=m.mpf(t);theta=lo+width*m.sin(t)**2
                        jacobian=width*m.sin(2*t)
                        return integrand(theta)*float(jacobian)
                    part,indicator=quad(transformed,0,math.pi/2,epsabs=quadrature_epsabs/max(1,len(edges)-1),epsrel=tolerance,limit=150)
                    value+=part;error+=indicator
        values.append(dict(tolerance=tolerance,value=value,quadrature_indicator=error,
            warnings=[str(w.message) for w in caught]))
    queue.put(dict(values=values,point_counts=counts,maximum_lens_residual=float(max_residual),precision_digits=50,contact_angles=[str(t) for t in contacts],rejected_native_proposals=rejected_proposals))
def main():
    os.sched_setaffinity(0,{0})
    data=json.loads((ROOT/'tests/diagnostics/results/recal2026/polar-quadrature-rework/fold-footprint-new-holdout/validation.json').read_text())
    inp=next(i for i in data['inputs'] if i['id']=='fresh-18-0.0')
    saved=next(r for r in csv.DictReader((ROOT/'figures/recal2026/adaptive-vbm-six-panel-20261014/inputs.tsv').open(),delimiter='\t') if r['geom_id']=='1361')
    out=[]
    for item in [inp,dict(saved,id='1361')]:
        queue=mp.Queue();p=mp.Process(target=calculate,args=(item,queue));start=time.monotonic();p.start();p.join(30)
        if p.is_alive():p.terminate();p.join();value=dict(valid=False,reason='reference_timeout')
        elif p.exitcode or queue.empty():value=dict(valid=False,reason='reference_failed')
        else:
            value=queue.get();a,b=[r['value'] for r in value['values']]
            value['relative_stability']=abs(a/b-1);value['valid']=value['relative_stability']<2e-7 and value['values'][-1]['quadrature_indicator']<2e-7*abs(b) and not value['values'][-1]['warnings']
        queue.close();value.update(id=item['id'],input=item,seconds=time.monotonic()-start);out.append(value)
        print(value,flush=True);(OUT/'independent-uniform-green.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
