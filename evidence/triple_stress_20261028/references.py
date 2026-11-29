import sys,os,json,subprocess,concurrent.futures,time
from pathlib import Path
P=Path(__file__).resolve().parent;D=P/'references';D.mkdir(exist_ok=True)
cases=json.loads((P/'cases.json').read_text())
def task(i,c,e):
 key=f'{i:04d}-{c["name"]}';f=D/(key+'-'+e+'.json')
 if f.exists():return key,e,'existing'
 # Endpoints, closest-to-t0 epoch and largest native/VBM discrepancy.
 indices={0,len(c['epochs'])-1,min(range(len(c['epochs'])),key=lambda j:abs(c['epochs'][j]-c['params']['t0']))}
 vf=P/'rows'/(key+'-value.json');rf=P/'rows'/(key+'-MultiPoly.json')
 if vf.exists() and rf.exists():
  a=json.loads(vf.read_text())['mu'];b=json.loads(rf.read_text())['mu'];indices.add(max(range(len(a)),key=lambda j:abs(a[j]/b[j]-1)))
 indices=sorted(indices);q=dict(c,epochs=[c['epochs'][j] for j in indices],rtol=1e-6,repeats=1);inp=D/(key+'-'+e+'.input.json');inp.write_text(json.dumps(q))
 try:
  r=subprocess.run([sys.executable,str(P/'campaign.py'),'--worker',str(inp),e],capture_output=True,text=True,timeout=45,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
  result=json.loads(r.stdout) if r.returncode==0 else dict(error=r.stderr,returncode=r.returncode)
 except Exception as exc:result=dict(error=str(exc))
 f.write_text(json.dumps(dict(indices=indices,result=result),indent=2));return key,e,'error' if 'error' in result else 'ok'
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
 jobs=[pool.submit(task,i,c,e) for i,c in enumerate(cases) for e in ['MultiPoly','NoPoly']]
 for j,f in enumerate(concurrent.futures.as_completed(jobs)):
  z=f.result();print(j,*z,flush=True);(P/'reference-status.json').write_text(json.dumps(dict(completed=j+1,total=len(jobs),updated=time.time())))
