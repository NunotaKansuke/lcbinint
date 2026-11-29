import sys,json,subprocess
from pathlib import Path
from vbm_check import D,R,engine,value,save
if len(sys.argv)>1:
    index=int(sys.argv[1]);method=sys.argv[2];tol=float(sys.argv[3]);case=json.loads((D/f'case-{index:03d}.json').read_text())['case'];b=engine(case,method)
    out=value(b,case['p'],.5,tol);save(D/f'isolated-vbm-{index:03d}-{method}-{tol}.json',dict(case=case,method=method,limb=.5,rtol=tol,**out));sys.exit()
for i in [50,54]:
    for method in ['Singlepoly','Multipoly','Nopoly']:
        for tol in [1e-6,1e-7]:
            try:
                child=subprocess.run([sys.executable,str(Path(__file__)),str(i),method,str(tol)],cwd=R,capture_output=True,text=True,timeout=30)
                if child.returncode:save(D/f'isolated-failure-{i:03d}-{method}-{tol}.json',dict(returncode=child.returncode,stderr=child.stderr))
            except subprocess.TimeoutExpired:save(D/f'isolated-failure-{i:03d}-{method}-{tol}.json',dict(error='30s single-call diagnostic budget exhausted'))
            print(i,method,tol,'done',flush=True)
