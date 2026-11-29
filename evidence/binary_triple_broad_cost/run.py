import ctypes as C, json, os, sys, time, statistics as S, subprocess, hashlib, signal
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent; R=D.parent.parent
os.sched_setaffinity(0,{0})
def save(path,data): path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def critical(m,l,beta):
    z=np.polynomial.Polynomial([0,1]); factors=[(z-v)**2 for v in l]
    full=np.polynomial.Polynomial([1]); total=np.polynomial.Polynomial([0j])
    for f in factors:full=full*f
    for j,mass in enumerate(m):
        term=np.polynomial.Polynomial([mass])
        for k,f in enumerate(factors):
            if k!=j:term=term*f
        total=total+term
    return (total-complex(np.exp(1j*beta))*full).roots()
def fixtures():
    cases=[]
    configs=[('binary','resonant', [.8,.2],[0,1]),('binary','close',[.5,.5],[0,.65]),('binary','wide',[1/1.1,.1/1.1],[0,1.6]),('binary','planetary',[1/1.001,.001/1.001],[0,1.2]),('triple','stellar',[.72,.2,.08],[0,1,-.4+.6j]),('triple','perturbed',[.695,.21,.095],[0,1.08,-.36+.64j]),('triple','planetary',[.985,.01,.005],[0,1.15,-.6+.7j])]
    for kind,label,m,l in configs:
        l=list(map(complex,l))
        for beta in [.12,1.7]:
            root=max(critical(m,l,beta),key=lambda z:z.real)
            source=lambda z:z-sum(mass/(z-v).conjugate() for mass,v in zip(m,l))
            c=source(root)
            near=lambda b:min(critical(m,l,b),key=lambda z:abs(z-root))
            tangent=(source(near(beta+1e-5))-source(near(beta-1e-5)))/2e-5
            normal=1j*tangent/abs(tangent)
            for rho in [.015,.15]:
                for offset in [.4,1.02]:
                    center=c+offset*rho*normal
                    p=([center.real,center.imag,rho,m[1]/m[0],l[1].real] if kind=='binary' else [center.real,center.imag,rho,m[1],m[2],l[1].real,l[2].real,l[2].imag])
                    cases.append(dict(id=len(cases),kind=kind,label=label,p=p,masses=m,lenses=[[v.real,v.imag]for v in l],beta=beta,offset=offset,critical=[root.real,root.imag],caustic=[c.real,c.imag],caustic_speed=abs(tangent)))
    return cases
def libs():
    # Separate ELF namespaces prevent symbols in the two diagnostic DSOs interposing.
    dl=C.CDLL('libdl.so.2');dl.dlmopen.argtypes=[C.c_long,C.c_char_p,C.c_int];dl.dlmopen.restype=C.c_void_p
    def isolated(path):
        h=dl.dlmopen(-1,os.fsencode(path),os.RTLD_NOW|os.RTLD_LOCAL);assert h
        return C.CDLL(str(path),handle=h)
    b=isolated(R/'evidence/triple_fejer_boundary_shape/binary-current.so');b.binary_create.argtypes=[C.POINTER(C.c_double)];b.binary_create.restype=C.c_void_p;b.binary_destroy.argtypes=[C.c_void_p];b.binary_evaluate.argtypes=[C.c_void_p,C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)]
    t=isolated(R/'evidence/triple_fejer_boundary_shape/final-native.so');t.create.restype=C.c_void_p;t.destroy.argtypes=[C.c_void_p];t.evaluate.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.POINTER(C.c_double)];t.reason.argtypes=[C.c_void_p];t.reason.restype=C.c_char_p
    br=isolated(D/'binary-router.so');br.screen.argtypes=[C.POINTER(C.c_double),C.c_double,C.c_double,C.POINTER(C.c_double)]
    tr=isolated(R/'evidence/triple_post_cleanup_performance/router.so');tr.create.argtypes=[C.POINTER(C.c_double),C.c_double,C.c_double];tr.create.restype=C.c_void_p;tr.destroy.argtypes=[C.c_void_p];tr.evaluate.argtypes=[C.c_void_p,C.c_double,C.c_double,C.c_double,C.POINTER(C.c_double)]
    return b,t,br,tr
def run_case(case):
    b,t,br,tr=libs();binary=case['kind']=='binary';p=(C.c_double*len(case['p']))(*case['p']);rows=[];excluded=[]
    for u in [0.,.5]:
        for tol in [1e-3,1e-4]:
            route=(C.c_double*32)()
            if binary:br.screen(p,u,tol,route)
            else:
                geometry=(C.c_double*9)(*[v for xy,m in zip(case['lenses'],case['masses'])for v in [*xy,m]])
                h=tr.create(geometry,u,tol);tr.evaluate(h,p[0],p[1],p[2],route);tr.destroy(h)
            method=int(route[0]);natural=(method==7 if binary else method in [2,3,4])
            if not natural:excluded.append(dict(limb=u,rtol=tol,method=method));continue
            modes=[0,1]if binary else[0,1,2]
            states={mode:b.binary_create(p)if binary else t.create()for mode in modes}
            if not all(states.values()):
                rows.append(dict(limb=u,rtol=tol,method=method,error='seed construction failed'))
                for h in states.values():
                    if h:(b.binary_destroy if binary else t.destroy)(h)
                continue
            samples={mode:[]for mode in modes};outputs={};reasons={}
            for i in range(13):
                order=modes[i%len(modes):]+modes[:i%len(modes)]
                if i%2:order=order[::-1]
                for mode in order:
                    out=(C.c_double*(16 if binary else 24))();start=time.thread_time_ns()
                    if binary:b.binary_evaluate(states[mode],u,tol,mode,out)
                    else:t.evaluate(states[mode],p,u,tol,mode,out)
                    elapsed=(time.thread_time_ns()-start)/1e6
                    outputs[mode]=[v if np.isfinite(v)else None for v in out]
                    if not binary:reasons[mode]=t.reason(states[mode]).decode()
                    if i>=3:samples[mode].append(elapsed)
            for h in states.values():(b.binary_destroy if binary else t.destroy)(h)
            med={k:S.median(v)for k,v in samples.items()}
            rows.append(dict(limb=u,rtol=tol,method=method,outputs=outputs,reasons=reasons,median_ms=med,raw_ms=samples,ratios={k:med[k]/med[0]for k in modes if k}))
            save(D/f"case-{case['id']:03d}.json",dict(case=case,rows=rows,excluded=excluded,status='RUNNING'))
    save(D/f"case-{case['id']:03d}.json",dict(case=case,rows=rows,excluded=excluded,status='COMPLETE'))
if __name__=='__main__':
    if len(sys.argv)>1:
        run_case(json.loads((D/'inputs.json').read_text())[int(sys.argv[1])]);sys.exit()
    cases=fixtures();save(D/'inputs.json',cases)
    paths=[Path(__file__),D/'binary-router.so',R/'evidence/triple_post_cleanup_performance/router.so',R/'evidence/triple_fejer_boundary_shape/binary-current.so',R/'evidence/triple_fejer_boundary_shape/final-native.so']
    save(D/'provenance.json',dict(head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),protocol='CPU0 thread CPU time; 3 warmups +10 rotating/reversed samples. Direct integral, no lightcurve. Binary exact seeds/support prepared outside timing equally for both modes; triple support preparation inside both modes. Cross-lens absolute times not directly comparable. Mode0=value, mode1=default gradient, triple mode2=experimental Fejer gradient. No derivative error adaptation. Per-disk process timeout90s; preserve all partial rows and exclusions.',hashes={str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest()for p in paths}))
    for case in cases:
        path=D/f"case-{case['id']:03d}.json"
        if path.exists()and json.loads(path.read_text())['status']=='COMPLETE':continue
        try:
            child=subprocess.run([sys.executable,str(Path(__file__)),str(case['id'])],cwd=R,capture_output=True,text=True,timeout=90)
            if child.returncode:save(D/f"failure-{case['id']:03d}.json",dict(returncode=child.returncode,stdout=child.stdout,stderr=child.stderr))
        except subprocess.TimeoutExpired:save(D/f"failure-{case['id']:03d}.json",dict(error='90s disk budget exhausted'))
        print(case['id'],case['kind'],case['label'],'saved',flush=True)
