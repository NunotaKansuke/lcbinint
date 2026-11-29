import json,pathlib,subprocess,sys,os,statistics
P=pathlib.Path(__file__).resolve().parent
os.sched_setaffinity(0,{0})
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
base=json.loads((P/'contact-conditions.json').read_text());refs={(r['case'],r['limb']):r['result']['samples'][-1] for r in base['references']}
report=dict(status='RUNNING',timing='persistent CPU0 workers, full support+integration C++ kernel, five warmups and 32 balanced alternating pairs per exact source/profile/tolerance',rows=[],pairs=[])
def save():(P/'cumulative-paired-contact-stream.json').write_text(json.dumps(report,indent=2)+'\n')
for condition in base['rows']:
 name=condition['case'];u=condition['limb'];tol=condition['rtol'];c=base['cases'][name];ref=refs[name,u]
 workers={e:subprocess.Popen([sys.executable,str(P/'cumulative_paired_stream.py'),e],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,bufsize=1) for e in ['before','after']}
 for w in workers.values():w.stdin.write(json.dumps(dict(case=c,limb=u,rtol=tol))+'\n');w.stdin.flush()
 def call(engine):
  w=workers[engine];w.stdin.write(json.dumps(c['source'])+'\n');w.stdin.flush();line=w.stdout.readline();assert line,(engine,w.stderr.read());return json.loads(line)
 for cycle in range(5):
  for e in ['before','after']:call(e)
 pairs=[]
 for cycle in range(32):
  r=dict(case=name,limb=u,rtol=tol,cycle=cycle)
  for e in (['before','after'] if cycle%2==0 else ['after','before']):
   v=call(e);r[e]=v;error=abs(v['mu']-ref['mu']);assert v['converged']==1 and error<=tol*abs(ref['mu']) and error<=v['error']+ref['error_estimate'],r
  pairs.append(r);report['pairs'].append(r)
 for w in workers.values():w.stdin.close();assert w.wait(timeout=10)==0,w.stderr.read()
 summary=dict(case=name,limb=u,rtol=tol,pairs=len(pairs),before_ms=1000*statistics.median(r['before']['seconds'] for r in pairs),after_ms=1000*statistics.median(r['after']['seconds'] for r in pairs),median_pair_speedup=statistics.median(r['before']['seconds']/r['after']['seconds'] for r in pairs))
 report['rows'].append(summary);save();print(summary,flush=True)
report.update(status='PASS',median_speedup=statistics.median(r['median_pair_speedup'] for r in report['rows']),minimum_speedup=min(r['median_pair_speedup'] for r in report['rows']),maximum_speedup=max(r['median_pair_speedup'] for r in report['rows']),faster_conditions=sum(r['median_pair_speedup']>1 for r in report['rows']));save()
