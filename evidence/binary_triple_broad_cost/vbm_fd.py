import sys,json,subprocess
from pathlib import Path
from vbm_check import engine,value,D,R,save
def check(index,method):
    data=json.loads((D/f'case-{index:03d}.json').read_text());case=data['case'];p=case['p'];raw=[];rows=[];cache={};u=0. if case['kind']=='binary'else .5
    path=D/f'vbm-fd-{index:03d}-{method}.json'
    def persist():save(path,dict(case=case,method=method,limb=u,rtol=1e-9,raw=raw,rows=rows,protocol='Independent VBM five-point value differences at three steps; agreement of step levels and both VBM methods is diagnostic, not a mathematical error bound.'))
    for j in ([1,2,4]if case['kind']=='binary'else[1,2,5]):
        base=max(2e-7,p[2]*.002 if j<3 else min(.0002,abs(p[j])*.002));sweep=[]
        for h in [base,base/2,base/4]:
            vals=[]
            for k in [-2,-1,1,2]:
                q=p.copy();q[j]+=h*k;key=tuple(q)
                if key not in cache:
                    b=engine(case,method,q);v=value(b,q,u,1e-9);cache[key]=v;raw.append(dict(p=q,output=v));persist()
                vals.append(cache[key]['mu'])
            sweep.append(dict(step=h,fd=sum(w*v for w,v in zip([1,-8,8,-1],vals))/(12*h)))
        rows.append(dict(parameter=j,sweep=sweep));persist();print(index,method,j,sweep,flush=True)
if __name__=='__main__':
    if len(sys.argv)>1:check(int(sys.argv[1]),sys.argv[2]);sys.exit()
    for i in [25,50]:
        for method in ['Singlepoly','Multipoly']:
            try:
                child=subprocess.run([sys.executable,str(Path(__file__)),str(i),method],cwd=R,capture_output=True,text=True,timeout=90)
                (D/f'vbm-fd-{i:03d}-{method}.log').write_text(child.stdout+child.stderr)
                if child.returncode:save(D/f'vbm-fd-failure-{i:03d}-{method}.json',dict(returncode=child.returncode))
            except subprocess.TimeoutExpired:save(D/f'vbm-fd-failure-{i:03d}-{method}.json',dict(error='90s diagnostic budget exhausted'))
            print(i,method,'done',flush=True)
