from pathlib import Path
import os,sys,subprocess,json
r=Path.cwd();e=r/'evidence/algebraic_lom_20261019';os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',JAX_ENABLE_X64='true',PYTHONDONTWRITEBYTECODE='1');os.sched_setaffinity(0,{0})
def run(args,log):
 print('RUN',log,flush=True)
 with (e/log).open('w') as f:subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True)
run(['cmake','-E','copy_directory','python/lcbinint','build-point-selector/lcbinint'],'copy-final.log')
run([sys.executable,'-B','evidence/default_api_route_audit_20261019/run_tests.py','tests/jax_ir/test_public_api.py','-k','binary_source_xallarap'],'binary-source-compatibility.log')
run([sys.executable,'-B','evidence/default_api_route_audit_20261019/run_tests.py','tests/regression/test_algebraic_boundary_orbit.py'],'orbital-final.log')
run([sys.executable,'-B',str(e/'refresh_timing.py')],'refresh-timing.log')
run([sys.executable,'-B','evidence/default_api_route_audit_20261019/run_tests.py','tests/regression','tests/jax_ir'],'full-tests-accepted.log')
(e/'ordered-finished.json').write_text(json.dumps({'completed':True,'all_stages_passed':True},indent=2))
print('ALL COMPLETE',flush=True)
