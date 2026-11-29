import json,pathlib,subprocess,sys,os,statistics
P=pathlib.Path(__file__).resolve().parent;os.sched_setaffinity(0,{0});report=dict(rows=[],samples=[])
for name,u,tol in [('regular',0.,.001),('contact',.5,.001),('contact',.5,.0001),('large',.5,.0001)]:
 c=next(q for f in (P/'conditions').glob('*-algebraic-*.json') if (q:=json.loads(f.read_text()))['name']==name and q['limb']==u and q['rtol']==tol);ref=json.loads((P/'references'/f'{name}-u{u}-i0.json').read_text())['result'];samples=[]
 for sequence in range(4):
  workers={e:subprocess.Popen([sys.executable,str(P/'paired_stream.py'),e],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1) for e in ['before','after']}
  for w in workers.values():w.stdin.write(json.dumps(c)+'\n');w.stdin.flush()
  for i in range(12):
   row=dict(case=name,limb=u,rtol=tol,sequence=sequence,index=i+1)
   for e in (['before','after'] if (sequence+i)%2 else ['after','before']):
    w=workers[e];w.stdin.write(json.dumps(c['case']['source'])+'\n');w.stdin.flush();line=w.stdout.readline();assert line,w.stderr.read();v=json.loads(line);error=abs(v['mu']-ref['mu']);assert v['converged'] and error<=tol*abs(ref['mu']) and error<=v['error']+ref['error_estimate'];row[e]=v
   samples.append(row);report['samples'].append(row)
  for w in workers.values():w.stdin.close();assert w.wait(timeout=10)==0,w.stderr.read()
 for i in range(12):
  r=[x for x in samples if x['index']==i+1];row=dict(case=name,limb=u,rtol=tol,index=i+1,before_ms=1000*statistics.median(x['before']['seconds'] for x in r),after_ms=1000*statistics.median(x['after']['seconds'] for x in r));report['rows'].append(row);print(row,flush=True)
report['status']='PASS';(P/'activation.json').write_text(json.dumps(report,indent=2)+'\n')
