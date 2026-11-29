from pathlib import Path
import sys,os,subprocess,json,hashlib
R=Path.cwd();E=R/'evidence/enclosure_arithmetic_20261020';os.sched_setaffinity(0,{0})
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='true',TMPDIR=str(E))
paths=list(R.glob('src/**/*.cpp'))+list(R.glob('src/**/*.hpp'))+list(R.glob('python/**/*.py'))+[R/'tests/unit/test_core.cpp']
def hashes():return {str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
initial=hashes();native=R/'build-point-selector/lcbinint/_lcbinint.cpython-310-x86_64-linux-gnu.so';nh=hashlib.sha256(native.read_bytes()).hexdigest()
(E/'final-source.json').write_text(json.dumps({'source':initial,'native_sha256':nh},indent=2))
def run(args,log):
 print('START',log,flush=True)
 with (E/log).open('w') as f:subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True)
 print('PASS',log,flush=True)
 (E/'validation-progress.json').write_text(json.dumps({'last_pass':log},indent=2))
run(['ctest','--test-dir','build-point-selector','--output-on-failure'],'ctest.log')
run([sys.executable,'-B',str(E/'routing.py')],'routing.log')
run([sys.executable,'-B',str(E/'accuracy_gate.py')],'accuracy.log')
run([sys.executable,'-B',str(E/'rho_fd.py')],'rho-fd.log')
run([sys.executable,'-B',str(E/'gradient_fd.py')],'gradient-fd.log')
run([sys.executable,'-B',str(E/'qvariant_gate.py'),'candidate'],'qvariant.log')
run([sys.executable,'-B',str(E/'run_tests.py'),'tests/regression','tests/jax_ir'],'full-tests.log')
assert hashes()==initial
assert hashlib.sha256(native.read_bytes()).hexdigest()==nh
(E/'verified.json').write_text(json.dumps({'all_passed':True,'source_unchanged':True,'native_sha256':nh},indent=2)+'\n')
print('ALL PASS',flush=True)
