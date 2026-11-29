from pathlib import Path
import os,subprocess,sys,json,statistics,time
r=Path.cwd();e=r/'evidence/orbital_cost_reduction_20261020';os.sched_setaffinity(0,{0});workers={};logs={};ready={};rows=[]
try:
 for mode in ['baseline','before','candidate','vbm','autodiff_vbm']:
  logs[mode]=(e/(mode+'-stderr.log')).open('w');script='external_worker.py' if mode in ['vbm','autodiff_vbm'] else 'lc_worker.py'
  workers[mode]=subprocess.Popen([sys.executable,'-B',str(e/script),mode],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=logs[mode],text=True,bufsize=1)
  line=workers[mode].stdout.readline();assert line,(mode,(e/(mode+'-stderr.log')).read_text()[-2000:]);ready[mode]=json.loads(line);assert ready[mode]['ready'];print('READY',mode,flush=True)
 for profile in ['uniform','paper_ld']:
  for kind in ['value','likelihood_reverse','changing_q']:
   modes=['baseline','before','candidate','vbm','autodiff_vbm'] if kind=='value' else ['baseline','before','candidate','autodiff_vbm']
   samples=[]
   for rep in range(11):
    samples_rep={};order=[(m,o) for m in modes for o in ['static','kepler']];shift=(rep*3)%len(order);order=order[shift:]+order[:shift]
    if rep%2:order.reverse()
    for mode,orbit in order:
     proc=workers[mode];proc.stdin.write(json.dumps({'orbit':orbit,'profile':profile,'kind':kind,'rep':rep})+'\n');proc.stdin.flush();line=proc.stdout.readline();assert line,(mode,'worker exited');samples_rep[mode+'__'+orbit]=json.loads(line)
    samples.append(samples_rep);print('PAIR',profile,kind,rep,flush=True)
   row={'profile':profile,'kind':kind,'samples':samples,'medians':{k:statistics.median(s[k]['seconds'] for s in samples) for k in samples[0]},'lom_overhead':{m:statistics.median(s[m+'__kepler']['seconds']/s[m+'__static']['seconds'] for s in samples) for m in modes},'speedup_before_to_candidate':{o:statistics.median(s['before__'+o]['seconds']/s['candidate__'+o]['seconds'] for s in samples) for o in ['static','kepler']},'speedup_baseline_to_candidate':{o:statistics.median(s['baseline__'+o]['seconds']/s['candidate__'+o]['seconds'] for s in samples) for o in ['static','kepler']}}
   rows.append(row);print(json.dumps({k:v for k,v in row.items() if k!='samples'}),flush=True);(e/'comparison-progress.json').write_text(json.dumps(rows,indent=2))
 (e/'comparison.json').write_text(json.dumps({'rows':rows,'ready':ready,'affinity':[0],'n':77843,'tolerance':1e-3,'sequential':True,'warmup_excluded':True},indent=2))
finally:
 for mode,proc in workers.items():
  if proc.poll() is None:
   try:proc.stdin.write('{"stop":true}\n');proc.stdin.flush();proc.wait(timeout=30)
   except Exception:proc.terminate();proc.wait(timeout=30)
  logs[mode].close()
