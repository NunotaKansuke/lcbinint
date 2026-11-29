from pathlib import Path
import os,sys,subprocess,time,json,signal,hashlib
P=Path(__file__).resolve().parent
os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
LIBS=['vbm_full','autodiff_full','vbm_geometry','autodiff_vbm','lcbinint','microjax','microlux']
def save(obj):
 temp=P/'status.tmp';temp.write_text(json.dumps(obj,indent=2)+'\n');temp.replace(P/'status.json')
def completed():return len([f for f in (P/'shards').glob('*/*.json') if f.name!='provenance.json'])
state={'pid':os.getpid(),'libraries':LIBS,'completed_conditions':completed(),'expected_conditions':252,'failed':[],'finished':False};save(state)
for lib in LIBS:
 log=open(P/(lib+'.log'),'a');p=subprocess.Popen([sys.executable,str(P/'worker.py'),lib],stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'})
 state['active']={'library':lib,'pid':p.pid};save(state);seen=None;last=time.monotonic();peak=0
 while p.poll() is None:
  try:
   progress=json.loads((P/'progress.json').read_text());tag=(progress.get('library'),progress.get('dataset'),progress.get('profile'),progress.get('phase'))
   if tag!=seen:seen=tag;last=time.monotonic()
   stat=Path('/proc')/str(p.pid)/'status';rss=next(int(l.split()[1])*1024 for l in stat.read_text().splitlines() if l.startswith('VmRSS:'));peak=max(peak,rss)
   state['active']={**progress,'pid':p.pid,'peak_rss_bytes':peak};state['completed_conditions']=completed();state['updated_unix']=time.time();save(state)
   if rss>8*1024**3 or time.monotonic()-last>900:
    state['failed'].append({'library':lib,'reason':'rss_or_progress_watchdog'});os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=20);break
  except (FileNotFoundError,StopIteration,json.JSONDecodeError):pass
  time.sleep(2)
 log.close()
 if p.returncode!=0:
  state['failed'].append({'library':lib,'exit_code':p.returncode});break
state['active']=None;state['completed_conditions']=completed();state['finished']=not state['failed'] and state['completed_conditions']==252;state['finished_unix']=time.time();save(state)
if state['finished'] and (P/'analyze.py').exists():subprocess.run([sys.executable,str(P/'analyze.py')],check=True)
