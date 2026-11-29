from pathlib import Path
import os,sys,signal,subprocess,time,json,hashlib,shutil
r=Path.cwd();e=r/'evidence/orbital_cost_reduction_20261020';os.sched_setaffinity(0,{0});os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',JAX_ENABLE_X64='true',PYTHONDONTWRITEBYTECODE='1',TMPDIR=str(e/'tmp'))
pid=json.loads((e/'comparison-pid.json').read_text())['pid']
print('WAIT first comparison',pid,flush=True)
while True:
 try:os.kill(pid,0)
 except ProcessLookupError:break
 time.sleep(3)
assert (e/'comparison.json').is_file()
parent=json.loads((e/'coordinator-pause.json').read_text())['pid'];os.kill(parent,signal.SIGTERM);os.kill(parent,signal.SIGCONT)
print('First comparison retained; previous waiting coordinator terminated',flush=True)
native=r/'build-point-selector/lcbinint/_lcbinint.cpython-310-x86_64-linux-gnu.so';first=json.loads((e/'validation-source.json').read_text());assert hashlib.sha256(native.read_bytes()).hexdigest()==first[str(native.relative_to(r))]
for name in ['lcbinint','lcbinint_jax']:shutil.copytree(r/'build-point-selector'/name,e/'newton-only'/name,dirs_exist_ok=True)
def run(args,log):
 print('START',log,flush=True);start=time.monotonic()
 with (e/log).open('w') as f:subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True)
 print('PASS',log,time.monotonic()-start,flush=True)
run(['cmake','--build','build-point-selector','-j','1'],'build-point-predictor.log')
paths=[r/p for p in subprocess.check_output(['git','diff','--name-only'],text=True).splitlines() if not p.startswith('evidence/')]+[r/'src/lcbinint/magnification/binary_caustic_tree.hpp',native]
hashes=lambda:{str(p.relative_to(r)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
start_hashes=hashes();(e/'validation2-source.json').write_text(json.dumps(start_hashes,indent=2))
run(['ctest','--test-dir','build-point-selector','--output-on-failure'],'ctest2.log')
run([sys.executable,'-B',str(e/'accuracy_gate.py')],'accuracy2-gate.log')
shutil.copy2(e/'accuracy-gate.json',e/'accuracy2-gate.json')
run([sys.executable,'-B',str(e/'gradient_gate.py')],'gradient2-gate.log')
shutil.copy2(e/'gradient-gate.json',e/'gradient2-gate.json')
run([sys.executable,'-B','evidence/default_api_route_audit_20261019/run_tests.py','tests/regression/test_algebraic_boundary_orbit.py'],'orbit-tests2.log')
run(['/usr/bin/time','-v',sys.executable,'-B',str(e/'compare2.py')],'comparison2.log')
run(['/usr/bin/time','-v',sys.executable,'-B','evidence/default_api_route_audit_20261019/run_tests.py','tests/regression','tests/jax_ir'],'full-tests2.log')
assert start_hashes==hashes(),'source or binary changed during final validation'
(e/'finished2.json').write_text(json.dumps({'all_passed':True,'source_unchanged':True},indent=2));print('ALL PASS',flush=True)
