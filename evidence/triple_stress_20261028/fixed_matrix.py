import sys,os,json,subprocess,concurrent.futures,time
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent.parent;D=P/'fixed-rows';D.mkdir(exist_ok=True)
cases=json.loads((P/'cases.json').read_text())
def task(i,c,e):
 key=f'{i:04d}-{c["name"]}';f=D/(key+'-'+e+'.json')
 if f.exists():return key,e,'existing'
 inp=P/'inputs'/(key+'.json')
 try:
  r=subprocess.run([sys.executable,str(P/'campaign.py'),'--worker',str(inp),e],capture_output=True,text=True,timeout=120,env=dict(os.environ,TRIPLE_STRESS_BUILD=str(R/'build-triple-native'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
  z=json.loads(r.stdout) if r.returncode==0 else dict(error=r.stderr,returncode=r.returncode)
 except Exception as exc:z=dict(error=str(exc))
 f.write_text(json.dumps(z,indent=2));return key,e,'error'if 'error'in z else'ok'
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
 jobs=[pool.submit(task,i,c,e)for i,c in enumerate(cases)for e in ['value','gradient']]
 for i,f in enumerate(concurrent.futures.as_completed(jobs)):
  print(i,*f.result(),flush=True);(P/'fixed-status.json').write_text(json.dumps(dict(completed=i+1,total=len(jobs),updated=time.time())))
