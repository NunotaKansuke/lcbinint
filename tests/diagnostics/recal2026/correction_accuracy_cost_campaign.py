"""Resumable single-worker correction/accuracy/cost benchmark."""
import argparse,csv,json,os,subprocess,sys,time,resource
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'tests/diagnostics/results/recal2026/correction-accuracy-cost-20261013'
def vbm_worker(sample_id,output):
 import statistics,VBMicrolensing
 r=json.loads((OUT/'inputs.json').read_text())[sample_id]
 def obj(target):
  v=VBMicrolensing.VBMicrolensing();v.Tol=1e-12;v.RelTol=target
  if r['c']:v.a1=r['c'];v.SetLDprofile(v.LDlinear)
  return v
 def call(v):
  f=v.BinaryMagDark if r['c'] else v.BinaryMag
  return float(f(r['s'],r['q'],-r['time'],r['y'],r['rho'],1e-12))
 reference=call(obj(1e-7));rows=[]
 for target in [1e-3,1e-4]:
  v=obj(target);call(v);times=[];mu=0
  for _ in range(3):
   t=time.perf_counter();mu=call(v);times.append(1000*(time.perf_counter()-t))
  rows.append(dict(target=target,magnification=mu,ms=statistics.median(times)))
 Path(output).write_text(json.dumps(dict(sample_id=sample_id,reference_1e7=reference,reference_saved_1e6=r['reference'],reference_gap=abs(reference-r['reference'])/abs(reference),timings=rows,module_path=VBMicrolensing.__file__),indent=2)+'\n')
def main():
 p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');p.add_argument('--vbm-worker',type=int);p.add_argument('--output');a=p.parse_args()
 if a.vbm_worker is not None:return vbm_worker(a.vbm_worker,a.output)
 cpu=min(os.sched_getaffinity(0));os.sched_setaffinity(0,{cpu})
 def limits():resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
 jobs=OUT/'jobs';jobs.mkdir(exist_ok=True)
 lines=(OUT/'input.tsv').read_text().splitlines();lines=lines[:8] if a.pilot else lines
 env={k:v for k,v in os.environ.items() if not k.startswith('LCBININT_')};env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
 started=time.time();completed=0;variants=[('pre-bennett','fixed'),('bennett','fixed'),('corrected','fixed'),('corrected','adaptive')]
 for line in lines:
  key=int(line.split()[0]);inp=jobs/f'{key:03d}-input.tsv';inp.write_text(line+'\n')
  # Rotate order per sample to avoid assigning one variant a fixed timing position.
  order=variants[key%4:]+variants[:key%4]
  tasks=[]
  for name,mode in order:
   label=f'{name}-{mode}';raw=jobs/f'{key:03d}-{label}.tsv';cmd=[str(OUT/('runner-'+name)),str(inp),str(raw),mode];tasks.append((label,raw,cmd,120))
  output=jobs/f'{key:03d}-vbm.json';tasks.append(('vbm',output,[sys.executable,__file__,'--vbm-worker',str(key),'--output',str(output)],30))
  for label,raw,cmd,timeout in tasks:
   status=jobs/f'{key:03d}-{label}.status.json'
   if status.exists() and json.loads(status.read_text())['state'] in ('completed','timeout','failed'):continue
   log=jobs/f'{key:03d}-{label}.log'
   with log.open('w') as stream:
    proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=stream,stderr=stream,preexec_fn=limits)
    (OUT/'status.json').write_text(json.dumps(dict(state='running',pid=os.getpid(),worker_pid=proc.pid,sample=key,variant=label,completed_samples=completed,total_samples=len(lines),elapsed_seconds=time.time()-started),indent=2)+'\n')
    try:code=proc.wait(timeout=timeout);state='completed' if code==0 else 'failed'
    except subprocess.TimeoutExpired:proc.kill();proc.wait();code=-9;state='timeout'
   status.write_text(json.dumps(dict(state=state,exit_code=code,sample_id=key,variant=label,command=cmd),indent=2)+'\n')
  completed+=1
  print(f'completed {completed}/{len(lines)} elapsed={time.time()-started:.1f}s',flush=True)
 (OUT/'status.json').write_text(json.dumps(dict(state='pilot_complete' if a.pilot else 'measurement_complete',pid=os.getpid(),completed_samples=completed,total_samples=len(lines),elapsed_seconds=time.time()-started),indent=2)+'\n')
if __name__=='__main__':main()
