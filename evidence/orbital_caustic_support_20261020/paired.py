from pathlib import Path
import os,subprocess,sys,json,statistics
r=Path.cwd();e=r/'evidence/orbital_caustic_support_20261020';os.sched_setaffinity(0,{0});workers={};logs={};ready={};rows=[]
try:
 for mode in ['baseline','candidate']:
  logs[mode]=(e/(mode+'-paired-stderr.log')).open('w')
  workers[mode]=subprocess.Popen([sys.executable,'-B',str(e/'paired_worker.py'),mode],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=logs[mode],text=True,bufsize=1)
  ready[mode]=json.loads(workers[mode].stdout.readline());assert ready[mode]['ready'];print('READY',mode,flush=True)
 for orbit in ['static','kepler']:
  for profile in ['uniform','paper_ld']:
   for kind in ['value','likelihood_reverse']+(['full_jacobian','changing_q'] if orbit=='kepler' else []):
    samples=[]
    for rep in range(3 if kind=='full_jacobian' else 7):
     result={}
     for mode in (['baseline','candidate'] if rep%2==0 else ['candidate','baseline']):
      proc=workers[mode];proc.stdin.write(json.dumps({'orbit':orbit,'profile':profile,'kind':kind,'rep':rep})+'\n');proc.stdin.flush();result[mode]=json.loads(proc.stdout.readline())
     samples.append(result)
    row={'orbit':orbit,'profile':profile,'kind':kind,'samples':samples,'baseline_median':statistics.median(x['baseline']['seconds'] for x in samples),'candidate_median':statistics.median(x['candidate']['seconds'] for x in samples),'paired_speedup':statistics.median(x['baseline']['seconds']/x['candidate']['seconds'] for x in samples)};rows.append(row);print(json.dumps(row),flush=True);(e/'paired-progress.json').write_text(json.dumps(rows,indent=2))
 (e/'paired.json').write_text(json.dumps({'rows':rows,'ready':ready,'affinity':sorted(os.sched_getaffinity(0)),'sequential_execution':True,'warmup_excluded':True,'float64':True,'n':77843,'tolerance':1e-3},indent=2))
finally:
 for mode,proc in workers.items():
  if proc.poll() is None:
   try:proc.stdin.write('{"stop":true}\n');proc.stdin.flush();proc.wait(timeout=30)
   except Exception:proc.terminate();proc.wait(timeout=30)
  logs[mode].close()
