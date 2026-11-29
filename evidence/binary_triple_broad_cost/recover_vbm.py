import json
from vbm_check import D,engine,value,save
# NoPoly exited with SIGSEGV on these equal-mass binary inputs before LD ran.
# Retain its partial results and run the two surviving methods independently.
for index in [10,11,14,15]:
    path=D/f'vbm-{index:03d}.json';data=json.loads(path.read_text());case=data['case'];rows=data['rows']
    for u in [0.,.5]:
        for method in ['Singlepoly','Multipoly']:
            for tol in [1e-6,1e-7]:
                if any(r['limb']==u and r['method']==method and r['rtol']==tol for r in rows):continue
                b=engine(case,method);rows.append(dict(limb=u,method=method,rtol=tol,**value(b,case['p'],u,tol)));save(path,dict(case=case,rows=rows))
    print('recovered',index,flush=True)
