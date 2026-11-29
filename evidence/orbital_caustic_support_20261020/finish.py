from pathlib import Path
import os,subprocess,sys,json,hashlib,time
r=Path.cwd();e=r/'evidence/orbital_caustic_support_20261020';os.sched_setaffinity(0,{0});os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',JAX_ENABLE_X64='true',PYTHONDONTWRITEBYTECODE='1',TMPDIR=str(e/'tmp'))
paths=[r/p for p in subprocess.check_output(['git','diff','--name-only'],text=True).splitlines() if not p.startswith('evidence/')]+[r/'src/lcbinint/magnification/binary_caustic_tree.hpp',r/'build-point-selector/lcbinint/_lcbinint.cpython-310-x86_64-linux-gnu.so']
hashes=lambda:{str(p.relative_to(r)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
start_hashes=hashes();(e/'validation-source.json').write_text(json.dumps(start_hashes,indent=2))
def run(args,log):
 print('START',log,flush=True);start=time.monotonic()
 with (e/log).open('w') as f:subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True)
 print('PASS',log,time.monotonic()-start,flush=True)
run(['ctest','--test-dir','build-point-selector','--output-on-failure'],'ctest-final.log')
run([sys.executable,'-B',str(e/'accuracy_gate.py')],'accuracy-gate.log')
run([sys.executable,'-B',str(e/'gradient_gate.py')],'gradient-gate.log')
run([sys.executable,'-B','evidence/default_api_route_audit_20261019/run_tests.py','tests/regression/test_algebraic_boundary_orbit.py'],'orbit-tests.log')
run([sys.executable,'-B',str(e/'paired.py')],'paired.log')
run(['/usr/bin/time','-v',sys.executable,'-B','evidence/default_api_route_audit_20261019/run_tests.py','tests/regression','tests/jax_ir'],'full-tests.log')
assert start_hashes==hashes(),'source or binary changed during validation'
(e/'finished.json').write_text(json.dumps({'all_passed':True,'source_unchanged':True},indent=2));print('ALL PASS',flush=True)
