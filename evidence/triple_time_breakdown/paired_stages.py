import pathlib,json,subprocess,statistics,os,sys
P=pathlib.Path(__file__).resolve().parent;B=P.parent/'triple_uniform_profile';os.sched_setaffinity(0,{0})
conditions=[json.loads(f.read_text()) for f in (B/'conditions').glob('*-algebraic-*.json')];rows=[];pairs=[]
for name in sorted(set(c['name'] for c in conditions)):
 for tol in [.001,.0001]:
  cs={u:next(c for c in conditions if (c['name'],c['limb'],c['rtol'])==(name,u,tol)) for u in [0.,.5]};ws={u:subprocess.Popen([sys.executable,str(B/'stages.py'),'after'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1) for u in cs}
  for u,w in ws.items():w.stdin.write(json.dumps(cs[u])+'\n');w.stdin.flush()
  def call(u,s):
   w=ws[u];w.stdin.write(json.dumps(s)+'\n');w.stdin.flush();return json.loads(w.stdout.readline())
  for _ in range(9):
   for u in cs:call(u,cs[u]['case']['source'])
  local=[]
  for cycle in range(16):
   for j,s in enumerate(cs[0.]['sources'][9:]):
    row=dict(case=name,rtol=tol,cycle=cycle,index=j,source=s)
    for u in ([0.,.5] if (cycle+j)%2==0 else [.5,0.]):
     v=call(u,s);ref=json.load(open(B/'references'/f'{name}-u{u}-i{j+1}.json'))['result'];error=abs(v['mu']-ref['mu']);assert v['converged'] and error<=tol*abs(ref['mu']) and error<=v['error']+ref['error_estimate'];row[str(u)]=v
    local.append(row);pairs.append(row)
  for u,w in ws.items():w.stdin.close();assert w.wait()==0,w.stderr.read()
  for u in cs:
   vs=[r[str(u)] for r in local];row=dict(case=name,rtol=tol,limb=u,calls=len(vs),median_ms=1000*statistics.median(v['seconds'] for v in vs),mean_ms=1000*statistics.mean(v['seconds'] for v in vs),stage_mean_ms=[1000*statistics.mean(v['stages'][j] for v in vs) for j in range(3)],stage_median_ms=[1000*statistics.median(v['stages'][j] for v in vs) for j in range(3)],samples_median=statistics.median(v['samples'] for v in vs),seed_native=sum(v['stages'][3] for v in vs),seed_continued=sum(v['stages'][4] for v in vs),median_paired_ld_ratio=statistics.median(r['0.5']['seconds']/r['0.0']['seconds'] for r in local))
   rows.append(row)
  (P/'paired-stages.json').write_text(json.dumps(dict(status='PASS',rows=rows,pairs=pairs),indent=2)+'\n');print(name,tol,rows[-2]['median_ms'],rows[-1]['median_ms'],rows[-1]['median_paired_ld_ratio'],flush=True)
