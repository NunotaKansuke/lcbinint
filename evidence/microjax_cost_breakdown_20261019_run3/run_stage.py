from pathlib import Path
import sys,os,subprocess,time,signal,json
p=Path(__file__).resolve().parent;stage=sys.argv[1];os.sched_setaffinity(0,{min(os.sched_getaffinity(0))});log=open(p/(stage+'.log'),'ab');c=subprocess.Popen([sys.executable,str(p/(stage+'.py'))],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'});start=time.time();peak=0
while c.poll() is None:
 try:
  rss=next(int(x.split()[1])*1024 for x in Path(f'/proc/{c.pid}/status').read_text().splitlines() if x.startswith('VmRSS:'));peak=max(peak,rss);(p/(stage+'-status.json')).write_text(json.dumps({'pid':c.pid,'coordinator_pid':os.getpid(),'peak_rss':peak,'updated_unix':time.time(),'elapsed':time.time()-start})+'\n')
  if rss>8*1024**3 or time.time()-start>2400:os.killpg(c.pid,signal.SIGTERM);c.wait(timeout=20);break
 except (FileNotFoundError,StopIteration):pass
 time.sleep(2)
(p/(stage+'-exit.json')).write_text(json.dumps({'exit_code':c.returncode,'peak_rss':peak,'finished_unix':time.time()})+'\n')
