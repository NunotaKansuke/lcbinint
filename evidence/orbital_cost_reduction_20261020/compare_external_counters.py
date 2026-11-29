from pathlib import Path
import os,subprocess,sys,json,statistics,time
r=Path.cwd();e=r/'evidence/orbital_cost_reduction_20261020';os.sched_setaffinity(0,{0});workers={};logs={};ready={};rows=[]
while not (e/'finished2.json').exists():time.sleep(3)
assert json.loads((e/'finished2.json').read_text())['all_passed']
try:
 for mode in ['vbm','autodiff_vbm']:
  logs[mode]=(e/(mode+'-counter-stderr.log')).open('w');workers[mode]=subprocess.Popen([sys.executable,'-B',str(e/'external_counter_worker.py'),mode],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=logs[mode],text=True,bufsize=1)
  line=workers[mode].stdout.readline();assert line,mode;ready[mode]=json.loads(line);print('READY',mode,flush=True)
 for profile in ['uniform','paper_ld']:
  for kind in ['value','likelihood_reverse']:
   modes=['vbm','autodiff_vbm'] if kind=='value' else ['autodiff_vbm'];samples=[]
   for rep in range(9):
    result={};order=[(m,o) for m in modes for o in ['static','kepler']]
    if rep%2:order.reverse()
    for mode,orbit in order:
     proc=workers[mode];proc.stdin.write(json.dumps({'orbit':orbit,'profile':profile,'kind':kind,'rep':rep})+'\n');proc.stdin.flush();result[mode+'__'+orbit]=json.loads(proc.stdout.readline())
    samples.append(result)
   row={'profile':profile,'kind':kind,'samples':samples,'medians':{k:statistics.median(s[k]['seconds'] for s in samples) for k in samples[0]},'lom_overhead':{m:statistics.median(s[m+'__kepler']['seconds']/s[m+'__static']['seconds'] for s in samples) for m in modes},'median_cycles':{k:statistics.median(s[k]['cycles'] for s in samples) for k in samples[0]},'cycle_lom_overhead':{m:statistics.median(s[m+'__kepler']['cycles']/s[m+'__static']['cycles'] for s in samples) for m in modes}}
   rows.append(row);print(json.dumps({k:v for k,v in row.items() if k!='samples'}),flush=True);(e/'external-counters-progress.json').write_text(json.dumps(rows,indent=2))
 (e/'external-counters.json').write_text(json.dumps({'rows':rows,'ready':ready,'sequential':True,'n':77843,'tolerance':1e-3,'affinity':[0]},indent=2))
finally:
 for mode,proc in workers.items():
  if proc.poll() is None:
   try:proc.stdin.write('{"stop":true}\n');proc.stdin.flush();proc.wait(timeout=30)
   except Exception:proc.terminate();proc.wait(timeout=30)
  logs[mode].close()
