from pathlib import Path
import os,subprocess,sys,json,time
r=Path.cwd();e=r/'evidence/algebraic_lom_profile_20261019';os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',JAX_ENABLE_X64='true',PYTHONDONTWRITEBYTECODE='1');os.sched_setaffinity(0,{0})
def run(args,log):
 print('START',log,flush=True);start=time.time()
 with (e/log).open('w') as f: subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True)
 print('PASS',log,'seconds',time.time()-start,flush=True)
run(['ctest','--test-dir','build-point-selector','--output-on-failure'],'ctest-final.log')
run([sys.executable,'-B',str(e/'quick.py')],'quick-final.log')
run([sys.executable,'-B',str(e/'measure.py')],'measurement.log')
run([sys.executable,'-B',str(e/'gradient_gate.py')],'gradient-gate.log')
run(['/usr/bin/time','-v',sys.executable,'-B','evidence/default_api_route_audit_20261019/run_tests.py','tests/regression','tests/jax_ir'],'full-tests.log')
(e/'final-finished.json').write_text(json.dumps({'all_passed':True}))
