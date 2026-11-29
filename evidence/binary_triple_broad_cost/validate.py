import ctypes as C,json,sys,subprocess,os,math
from pathlib import Path
from run import D,R,libs,save
def check_case(index):
    data=json.loads((D/f'case-{index:03d}.json').read_text());case=data['case'];binary=case['kind']=='binary';b,t,_,_=libs();p=case['p'];raw=[];rows=[];cache={}
    def call(x,u):
        key=(tuple(x),u)
        if key in cache:return cache[key]
        ptr=(C.c_double*len(x))(*x);out=(C.c_double*(16 if binary else 24))()
        if binary:
            h=b.binary_create(ptr)
            if not h:raise RuntimeError('finite-difference seed construction failed')
            b.binary_evaluate(h,u,1e-10,0,out);b.binary_destroy(h)
        else:
            h=t.create();t.evaluate(h,ptr,u,1e-10,0,out);t.destroy(h)
        o=list(out);assert all(math.isfinite(v)for v in o),o
        cache[key]=o;raw.append(dict(p=x,limb=u,output=o));persist();return o
    def persist():save(D/f'fd-{index:03d}.json',dict(case=case,scalar_rtol=1e-10,protocol='Independent value-only five-point differences at h,h/2,h/4. Uncertainty=last two FD difference + both propagated scalar error estimates. Offline gate 1e-4+2e-4*abs(reference), requires uncertainty<half gate. Runtime meshes use values only.',raw=raw,rows=rows))
    for u in [0.,.5]:
        selected=[r for r in data['rows']if r.get('limb')==u and 'outputs'in r]
        if not selected:continue
        for j in range(len(p)):
            # Do not cross a physical caustic tangency by a large FD displacement.
            base=(p[2]*.002 if j<3 else min(.0002,abs(p[j])*.002))
            base=max(base,2e-7);sweep=[]
            for step in [base,base/2,base/4]:
                vals=[]
                for k in [-2,-1,1,2]:
                    q=p.copy();q[j]+=k*step;vals.append(call(q,u))
                w=[1,-8,8,-1];fd=sum(a*v[0]for a,v in zip(w,vals))/(12*step);err=sum(abs(a)*v[1]for a,v in zip(w,vals))/(12*step)
                ok=all(v[2]and(v[9]if binary else v[3])for v in vals)
                sweep.append(dict(step=step,fd=fd,propagated_error=err,converged=ok))
            ref=sweep[-1]['fd'];unc=abs(ref-sweep[-2]['fd'])+sweep[-1]['propagated_error']+sweep[-2]['propagated_error'];budget=1e-4+2e-4*abs(ref)
            for result in selected:
                for mode,out in result['outputs'].items():
                    if mode=='0':continue
                    g=out[(10 if binary else 12)+j];resolved=all(s['converged']for s in sweep)and unc<budget*.5
                    rows.append(dict(limb=u,rtol=result['rtol'],mode=mode,parameter=j,gradient=g,reference=ref,uncertainty=unc,budget=budget,resolved=resolved,ratio=(abs(g-ref)+unc)/budget,passed=resolved and abs(g-ref)+unc<=budget,sweep=sweep))
            persist()
            print(index,u,j,'resolved',resolved,'maxratio',max(r['ratio']for r in rows if r['parameter']==j and r['limb']==u),flush=True)
    persist()
if __name__=='__main__':
    if len(sys.argv)>1:check_case(int(sys.argv[1]));sys.exit()
    groups={}
    for path in sorted(D.glob('case-*.json')):
        a=json.loads(path.read_text());ratios=[r['ratios']['1']for r in a['rows']if 'ratios'in r]
        if not ratios:continue
        key=(a['case']['kind'],a['case']['label']);score=max(ratios)
        if key not in groups or score>groups[key][0]:groups[key]=(score,a['case']['id'])
    selected=[v[1]for v in groups.values()];save(D/'fd-selected.json',dict(selection='Largest default-gradient overhead within each lens geometry, chosen after timing; all parameters, U/LD, both tolerances; intentionally difficult subset, not random accuracy certification.',ids=selected))
    for index in selected:
        try:
            child=subprocess.run([sys.executable,str(Path(__file__)),str(index)],cwd=R,capture_output=True,text=True,timeout=120)
            (D/f'fd-{index:03d}.log').write_text(child.stdout+child.stderr)
            if child.returncode:save(D/f'fd-failure-{index:03d}.json',dict(returncode=child.returncode))
        except subprocess.TimeoutExpired:save(D/f'fd-failure-{index:03d}.json',dict(error='120s reference budget exhausted; partial observations retained'))
        print('FD',index,'done',flush=True)
