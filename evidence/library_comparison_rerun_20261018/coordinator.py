"""Sequential, restartable per-case/per-library benchmark with bounded workers."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LIBRARIES = ['lcbinint', 'vbm', 'microlux', 'microjax', 'autodiff_vbm']
INPUT = ROOT / 'evidence/library_comparison_20261016/corrected_value_gradient_12cases/inputs.json'
CASES = [c['id'] for c in json.loads(INPUT.read_text())['cases']]

def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    scratch = HERE / 'scratch'
    scratch.mkdir(exist_ok=True)
    env_base = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', TMPDIR=str(scratch),
                    XDG_CACHE_HOME=str(scratch/'cache'), MPLCONFIGDIR=str(scratch/'mpl'),
                    OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    identity = {'runner_sha256': hashlib.sha256((HERE/'benchmark.py').read_bytes()).hexdigest(),
                'input_sha256': hashlib.sha256(INPUT.read_bytes()).hexdigest(),
                'native_sha256': hashlib.sha256((ROOT/'build-route-unified/lcbinint/_lcbinint.cpython-310-x86_64-linux-gnu.so').read_bytes()).hexdigest(),
                'python_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sorted((ROOT/'python/lcbinint').glob('*.py'))},
                'cpu_affinity': sorted(os.sched_getaffinity(0)), 'timeout_seconds': 900,
                'worker_rss_limit_bytes': 8*1024**3, 'workers': 1, 'repetitions': 3,
                'base_head': subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()}
    manifest = HERE/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise RuntimeError('campaign identity changed; preserve existing results')
    save(manifest, identity)
    cases = CASES[:1] if args.smoke else CASES
    tasks = [(case,lib) for case in cases for lib in LIBRARIES]
    state = {'pid':os.getpid(),'ppid':os.getppid(),'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
             'mode':'smoke' if args.smoke else 'full','requested_tasks':len(tasks),'completed':[],'failed':[]}
    for case,lib in tasks:
        target = HERE/'shards'/case/lib
        target.mkdir(parents=True,exist_ok=True)
        record_path=target/'task.json'
        if record_path.exists():
            prior=json.loads(record_path.read_text())
            (state['completed'] if prior['status']=='completed' else state['failed']).append([case,lib])
            continue
        env=dict(env_base,LCBININT_BENCH_CASES=case,LCBININT_BENCHMARK_OUT=str(target),
                 LCBININT_SKIP_LIBRARIES=','.join(x for x in LIBRARIES if x!=lib))
        started=time.monotonic(); peak=0; reason=None
        with (target/'worker.log').open('w') as log:
            child=subprocess.Popen([sys.executable,str(HERE/'benchmark.py')],cwd=ROOT,env=env,
                                   stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            while child.poll() is None:
                try:
                    status=Path(f'/proc/{child.pid}/status').read_text()
                    rss=int(next(x.split()[1] for x in status.splitlines() if x.startswith('VmRSS:')))*1024
                    peak=max(peak,rss)
                except (FileNotFoundError,StopIteration):pass
                elapsed=time.monotonic()-started
                if elapsed>identity['timeout_seconds']:reason='timeout'
                if peak>identity['worker_rss_limit_bytes']:reason='rss_limit'
                state['active']={'case':case,'library':lib,'pid':child.pid,'elapsed_seconds':elapsed,'peak_rss_bytes':peak}
                state['updated_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
                save(HERE/'status.json',state)
                if reason:
                    os.killpg(child.pid,signal.SIGKILL);child.wait();break
                time.sleep(2)
        result={'case':case,'library':lib,'exit_code':child.returncode,'reason':reason,
                'wall_seconds':time.monotonic()-started,'peak_rss_bytes':peak}
        summary=target/'summary.json'
        errors=[]
        if summary.exists():
            data=json.loads(summary.read_text())
            entry=data.get('cases',{}).get(case,{})
            phases=['value'] if lib=='vbm' else ['value','value_plus_gradient']
            errors=[phase for phase in phases if f'{lib}_{phase}' not in entry.get('timing',{})]
        else: errors=['missing_summary']
        result['missing_phases']=errors
        result['status']='completed' if child.returncode==0 and not reason and not errors else 'failed'
        save(record_path,result)
        state['completed' if result['status']=='completed' else 'failed'].append([case,lib])
        state.pop('active',None);save(HERE/'status.json',state)
    state['finished']=True;state['updated_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    save(HERE/'status.json',state)
    if not args.smoke:
        subprocess.run([sys.executable,str(HERE/'aggregate.py')],cwd=ROOT,env=env_base,check=True)
    print(json.dumps(state),flush=True)

if __name__=='__main__':main()
