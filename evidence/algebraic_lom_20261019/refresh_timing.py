from pathlib import Path
import hashlib,json,subprocess,sys,os,shutil
r=Path.cwd();e=r/'evidence/algebraic_lom_20261019';os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',JAX_ENABLE_X64='true',PYTHONDONTWRITEBYTECODE='1');os.sched_setaffinity(0,{0})
paths=[r/p for p in subprocess.check_output(['git','diff','--name-only'],text=True).splitlines() if p.startswith(('python/','src/'))]
paths.append(next((r/'build-point-selector/lcbinint').glob('_lcbinint*.so')))
def hashes():return {str(p.relative_to(r)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
before=hashes();(e/'measurement-source.json').write_text(json.dumps(before,indent=2)+'\n')
shutil.copy2(e/'benchmark.json',e/'ordered-first-benchmark.json')
with (e/'benchmark-pinned.log').open('w') as out:subprocess.run([sys.executable,'-B',str(e/'benchmark.py')],stdout=out,stderr=subprocess.STDOUT,check=True)
assert hashes()==before
(e/'measurement-source-verified.json').write_text(json.dumps({'passed':True,'sources_unchanged_during_timing':True},indent=2)+'\n')
