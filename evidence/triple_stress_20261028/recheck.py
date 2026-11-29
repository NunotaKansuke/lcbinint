import json,subprocess,sys,os
from pathlib import Path
P=Path(__file__).resolve().parent
analysis=json.loads((P/'analysis.json').read_text());out=P/'rechecks';out.mkdir(exist_ok=True)
for s in analysis['suspects']:
 for tol in [1e-5,1e-7]:
  c=dict(s['condition'],rtol=tol);key=f"{s['key']}-j{s['index']}-r{tol}";inp=out/(key+'.input.json');inp.write_text(json.dumps(c))
  for e in ['value','gradient','SinglePoly','MultiPoly','NoPoly']:
   f=out/(key+'-'+e+'.json')
   if f.exists():continue
   try:
    r=subprocess.run([sys.executable,str(P/'campaign.py'),'--worker',str(inp),e],capture_output=True,text=True,timeout=120,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
    z=json.loads(r.stdout) if r.returncode==0 else dict(error=r.stderr,returncode=r.returncode)
   except Exception as exc:z=dict(error=str(exc))
   f.write_text(json.dumps(z,indent=2));print(key,e,z.get('mu',z.get('error')),flush=True)
