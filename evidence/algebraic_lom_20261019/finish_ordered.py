from pathlib import Path
import os,sys,subprocess,json
r=Path.cwd();e=r/'evidence/algebraic_lom_20261019'
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',JAX_ENABLE_X64='true',PYTHONDONTWRITEBYTECODE='1');os.sched_setaffinity(0,{0})
def run(args,log):
 print('RUN',log,flush=True)
 with (e/log).open('w') as f:subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True)
run(['cmake','--build','build-point-selector','-j','1'],'build-ordered.log')
run(['cmake','-E','copy_directory','python/lcbinint','build-point-selector/lcbinint'],'copy-lc.log')
run(['cmake','-E','copy_directory','python/lcbinint_jax','build-point-selector/lcbinint_jax'],'copy-jax.log')
run(['ctest','--test-dir','build-point-selector','--output-on-failure'],'ctest-ordered.log')
run([sys.executable,'-B','evidence/default_api_route_audit_20261019/run_tests.py','tests/regression/test_algebraic_boundary_orbit.py','tests/regression/test_terrestrial_parallax.py','tests/jax_ir/test_time_limit.py'],'targeted-ordered.log')
run([sys.executable,'-B',str(e/'gradient_gate.py')],'gradient-gate.log')
run([sys.executable,'-B',str(e/'benchmark.py')],'benchmark-ordered.log')
run([sys.executable,'-B',str(e/'parity.py'),'before'],'before-disks-parity.log')
run([sys.executable,'-B',str(e/'parity.py'),'after'],'after-disks-parity.log')
run([sys.executable,'-B',str(e/'group_benchmark.py'),'before'],'before-group.log')
run([sys.executable,'-B',str(e/'group_benchmark.py'),'after'],'after-group.log')
run([sys.executable,'-B','evidence/default_api_route_audit_20261019/run_tests.py','tests/regression','tests/jax_ir'],'full-tests-ordered.log')
(e/'ordered-finished.json').write_text(json.dumps({'completed':True,'all_stages_passed':True},indent=2))
print('ALL COMPLETE',flush=True)
