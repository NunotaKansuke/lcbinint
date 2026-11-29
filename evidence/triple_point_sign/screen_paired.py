import json,subprocess,statistics,pathlib,os
os.sched_setaffinity(0,{0});P=pathlib.Path(__file__).resolve().parent;report=[]
for name in ['regular','contact']:
 for tol in [1e-3,1e-4]:
  for u in [0.,.5]:
   c=next(q for f in (P/'conditions').glob('*-algebraic-*.json') if (q:=json.loads(f.read_text()))['name']==name and q['rtol']==tol and q['limb']==u)
   g=c['case'];inp=' '.join(map(str,g['source']+[g['rho']]+[v for z,m in zip(g['lenses'],g['masses']) for v in (*z,m)]));pairs=[]
   for cycle in range(12):
    pair={}
    for engine in (['point-before','point-final'] if cycle%2 else ['point-final','point-before']):
     v=subprocess.run([str(P/engine),'algebraic','0',str(u),str(tol),'12'],input=inp,text=True,capture_output=True,check=True);a=[json.loads(x) for x in v.stdout.splitlines()];assert all(x['converged'] for x in a);pair[engine]=dict(seconds=statistics.median(x['seconds'] for x in a[3:]),nodes=a[-1]['nodes'],mu=a[-1]['mu'])
    pairs.append(pair)
   row=dict(case=name,rtol=tol,limb=u,speedup=statistics.median(x['point-before']['seconds']/x['point-final']['seconds'] for x in pairs),pairs=pairs);report.append(row);print(name,tol,u,row['speedup'],pairs[-1],flush=True)
(P/'screen-paired.json').write_text(json.dumps(report,indent=2)+'\n')
