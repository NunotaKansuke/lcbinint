"""One active worker, grouped JIT reuse, per-geometry checkpoints and watchdog."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
LIBS=['lcbinint','vbm','microlux','microjax','autodiff_vbm']
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,data):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(path)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');parser.add_argument('--native-smoke',action='store_true');args=parser.parse_args()
    smoke=args.smoke or args.native_smoke
    libraries=LIBS[:2] if args.native_smoke else LIBS
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
    cohort=json.loads((HERE/'inputs.json').read_text());ids=[c['id'] for c in cohort['cases']]
    identity={'input_sha256':digest(HERE/'inputs.json'),'worker_sha256':digest(HERE/'worker.py'),'helper_sha256':digest(ROOT/'evidence/library_comparison_rerun_20261018/benchmark.py'),'native_sha256':digest(ROOT/'build-route-unified/lcbinint/_lcbinint.cpython-310-x86_64-linux-gnu.so'),'python_source_sha256':{str(p.relative_to(ROOT)):digest(p) for p in sorted((ROOT/'python/lcbinint').glob('*.py'))},'cpu_affinity':sorted(os.sched_getaffinity(0)),'active_workers':1,'monitored_worker_rss_limit_bytes':8*1024**3,'case_timeout_seconds':900,'repetitions':7,'case_group_size':3,'base_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()}
    manifest=HERE/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())!=identity:raise RuntimeError('Campaign identity changed; preserve existing measurements.')
    save(manifest,identity)
    scratch=HERE/'scratch';scratch.mkdir(exist_ok=True)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',TMPDIR=str(scratch),XDG_CACHE_HOME=str(scratch/'cache'),MPLCONFIGDIR=str(scratch/'mpl'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    selected=ids[:1] if smoke else ids
    groups=[selected[i:i+3] for i in range(0,len(selected),3)]
    state={'pid':os.getpid(),'ppid':os.getppid(),'mode':'smoke' if smoke else 'full','started_unix':time.time(),'requested_geometry_library_pairs':len(selected)*len(libraries),'completed':[],'failed':[]}
    def recount():
        state['completed']=[]
        for case in selected:
            for lib in libraries:
                p=HERE/'shards'/case/lib/'result.json'
                if p.exists():state['completed'].append([case,lib])
    recount()
    for group_index,group in enumerate(groups):
        for lib in libraries:
            pending=[case for case in group if not (HERE/'shards'/case/lib/'result.json').exists()]
            if not pending:continue
            batch=f'g{group_index:02}'
            job=HERE/'jobs'/f'{batch}-{lib}';job.mkdir(parents=True,exist_ok=True)
            start=time.time();peak=0;reason=None;active_case=None
            with (job/'worker.log').open('w') as log:
                child=subprocess.Popen([sys.executable,str(HERE/'worker.py'),'--library',lib,'--cases',','.join(pending),'--batch-id',batch],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                while child.poll() is None:
                    current={};p=HERE/f'worker-{batch}-{lib}.json'
                    if p.exists():
                        try:current=json.loads(p.read_text())
                        except json.JSONDecodeError:pass
                    if current.get('pid')!=child.pid:current={}
                    active_case=current.get('case')
                    elapsed=time.time()-current.get('case_started_unix',start)
                    try:
                        status=Path(f'/proc/{child.pid}/status').read_text()
                        rss=int(next(x.split()[1] for x in status.splitlines() if x.startswith('VmRSS:')))*1024;peak=max(peak,rss)
                    except (FileNotFoundError,StopIteration):pass
                    if elapsed>900:reason='case_timeout'
                    if peak>identity['monitored_worker_rss_limit_bytes']:reason='rss_limit'
                    state['active']={'library':lib,'batch':batch,'cases':pending,'case':active_case,'phase':current.get('phase','import'),'pid':child.pid,'case_elapsed_seconds':elapsed,'sampled_peak_rss_bytes':peak}
                    state['updated_unix']=time.time();recount();save(HERE/'status.json',state)
                    if reason:os.killpg(child.pid,signal.SIGKILL);child.wait();break
                    time.sleep(2)
            result={'library':lib,'cases':pending,'pid':child.pid,'exit_code':child.returncode,'reason':reason,'wall_seconds':time.time()-start,'sampled_peak_rss_bytes':peak}
            save(job/'job.json',result)
            for case in pending:
                if not (HERE/'shards'/case/lib/'result.json').exists():state['failed'].append({'case':case,'library':lib,'job':str(job),'reason':reason or f'exit_{child.returncode}'})
            state.pop('active',None);recount();save(HERE/'status.json',state)
    state['finished']=True;state['finished_unix']=time.time();recount();save(HERE/'status.json',state)
    if not smoke:subprocess.run([sys.executable,str(HERE/'analyze.py')],cwd=ROOT,env=env,check=True)
    print(json.dumps(state),flush=True)
if __name__=='__main__':main()
