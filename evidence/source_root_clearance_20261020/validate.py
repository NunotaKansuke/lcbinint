from pathlib import Path
import os,sys,json,hashlib,subprocess,time
r=Path.cwd();e=r/'evidence/source_root_clearance_20261020'
os.sched_setaffinity(0,{0});os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',TMPDIR=str(e/'tmp'),PYTHONDONTWRITEBYTECODE='1')
paths=[r/p for p in json.loads((e/'before-source.json').read_text())]+[r/'src/lcbinint/magnification/binary_caustic_radial_tree.hpp']
def hashes():return {str(p.relative_to(r)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
initial=hashes();(e/'validation-source.json').write_text(json.dumps(initial,indent=2))
def run(args,log):
 print('START',log,flush=True);start=time.monotonic()
 with (e/log).open('w') as f:subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True)
 print('PASS',log,time.monotonic()-start,flush=True)
run([sys.executable,'-B',str(e/'routing.py')],'routing.log')
run(['ctest','--test-dir','build-point-selector','--output-on-failure'],'ctest.log')
run([sys.executable,'-B','evidence/default_api_route_audit_20261019/run_tests.py','tests/regression/test_moving_caustic_geometry.py','tests/regression/test_algebraic_boundary_orbit.py'],'focused-tests.log')
run([sys.executable,'-B',str(e/'accuracy_gate.py')],'accuracy-gate.log')
run([sys.executable,'-B',str(e/'gradient_gate.py')],'gradient-gate.log')
run([sys.executable,'-B','evidence/default_api_route_audit_20261019/run_tests.py','tests/regression','tests/jax_ir'],'full-tests.log')
assert initial==hashes(),'source or native changed during validation'
(e/'finished.json').write_text(json.dumps({'all_passed':True,'source_unchanged':True},indent=2))
print('ALL PASS',flush=True)
