import json,ctypes as C,math
from run import D,libs,save
# A near-tangent disk can cross a topology transition in the initial FD stencil.
# Extend the offline step study; this never changes a production integration mesh.
index=25;data=json.loads((D/f'case-{index:03d}.json').read_text());case=data['case'];p=case['p'];b,*_=libs();raw=[];rows=[];cache={}
old=json.loads((D/f'fd-{index:03d}.json').read_text())
for r in old['raw']:cache[(tuple(r['p']),r['limb'])]=r['output']
def persist():save(D/'binary-planetary-refined-fd.json',dict(case=case,scalar_rtol=1e-10,protocol='Extend original scalar five-point FD to nine halvings. Select the consecutive three-level window with smallest uncertainty = sum of two FD changes + three propagated scalar errors. Keep every step and require reference uncertainty < half the unchanged 1e-4+2e-4*abs(ref) offline gate. Original unresolved results remain intact.',raw=raw,rows=rows))
for u in [0.,.5]:
    for j in range(5):
        base=max(2e-7,p[2]*.002 if j<3 else min(.0002,abs(p[j])*.002));sweep=[]
        for level in range(9):
            step=base/2**level;vals=[]
            for k in [-2,-1,1,2]:
                q=p.copy();q[j]+=k*step;key=(tuple(q),u)
                if key not in cache:
                    h=b.binary_create((C.c_double*5)(*q));out=(C.c_double*16)();b.binary_evaluate(h,u,1e-10,0,out);b.binary_destroy(h)
                    cache[key]=list(out);raw.append(dict(p=q,limb=u,output=[v if math.isfinite(v)else None for v in out]));persist()
                vals.append(cache[key])
            fd=sum(w*v[0]for w,v in zip([1,-8,8,-1],vals))/(12*step);error=sum(abs(w)*v[1]for w,v in zip([1,-8,8,-1],vals))/(12*step)
            sweep.append(dict(step=step,fd=fd,error=error if math.isfinite(error)else None,converged=all(v[2]and v[9]and math.isfinite(v[1])for v in vals)))
        candidates=[]
        for n in range(2,len(sweep)):
            s=sweep[n-2:n+1]
            if not all(z['converged']for z in s):continue
            unc=abs(s[2]['fd']-s[1]['fd'])+abs(s[1]['fd']-s[0]['fd'])+sum(z['error']for z in s);candidates.append((unc,n))
        if not candidates:rows.append(dict(limb=u,parameter=j,resolved=False,sweep=sweep));persist();continue
        unc,n=min(candidates);ref=sweep[n]['fd'];budget=1e-4+2e-4*abs(ref)
        for r in data['rows']:
            if r['limb']!=u:continue
            gradient=r['outputs']['1'][10+j];rows.append(dict(limb=u,parameter=j,rtol=r['rtol'],reference=ref,gradient=gradient,uncertainty=unc,budget=budget,resolved=unc<budget/2,ratio=(abs(gradient-ref)+unc)/budget,passed=unc<budget/2 and abs(gradient-ref)+unc<=budget,sweep=sweep,selected_level=n))
        persist();print(u,j,ref,unc,'level',n,'pass',rows[-1].get('passed'),flush=True)
