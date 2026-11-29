import json,sys,subprocess,math
from pathlib import Path
from run import D,R,save
import VBMicrolensing as V
def engine(case,method,p=None):
    p=case['p']if p is None else p
    b=V.VBMicrolensing();b.SetMethod(getattr(b.Method,method));b.Tol=0.;b.a2=0.
    if case['kind']=='binary':
        m=[1/(1+p[3]),p[3]/(1+p[3])];l=[[0,0],[p[4],0]]
    else:m=[1-p[3]-p[4],p[3],p[4]];l=[[0,0],[p[5],0],[p[6],p[7]]]
    b.SetLensGeometry([v for xy,mass in zip(l,m)for v in [*xy,mass]])
    return b
def value(b,p,u,tol):
    b.RelTol=tol;b.a1=u
    mu=b.MultiMag(*p[:3])if u==0 else b.MultiMagDark(*p[:3],0.)
    return dict(mu=mu if math.isfinite(mu)else None,annuli=getattr(b,'nannuli',None),samples=getattr(b,'NPS',None))
def check(index):
    data=json.loads((D/f'case-{index:03d}.json').read_text());case=data['case'];rows=[]
    for u in sorted(set(r['limb']for r in data['rows'])):
        for method in ['Singlepoly','Multipoly','Nopoly']:
            b=engine(case,method)
            for tol in [1e-6,1e-7]:
                out=value(b,case['p'],u,tol);rows.append(dict(limb=u,method=method,rtol=tol,**out));save(D/f'vbm-{index:03d}.json',dict(case=case,rows=rows))
if __name__=='__main__':
    if len(sys.argv)>1:check(int(sys.argv[1]));sys.exit()
    for f in sorted(D.glob('case-*.json')):
        data=json.loads(f.read_text());index=data['case']['id']
        if not data['rows']:continue
        try:
            child=subprocess.run([sys.executable,str(Path(__file__)),str(index)],cwd=R,capture_output=True,text=True,timeout=45)
            if child.returncode:save(D/f'vbm-failure-{index:03d}.json',dict(returncode=child.returncode,stderr=child.stderr))
        except subprocess.TimeoutExpired:save(D/f'vbm-failure-{index:03d}.json',dict(error='45s diagnostic budget exhausted; partial values retained'))
        print('VBM',index,'done',flush=True)
