from pathlib import Path
import subprocess,sys,json,os,hashlib
import numpy as np
r=Path.cwd();e=r/'evidence/algebraic_lom_20261019';python=sys.executable
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',JAX_ENABLE_X64='true',PYTHONDONTWRITEBYTECODE='1')
os.sched_setaffinity(0,{0})
def run(args,log):
 print('RUN',log,flush=True)
 with (e/log).open('w') as f:subprocess.run(args,stdout=f,stderr=subprocess.STDOUT,check=True)
run([python,'-B',str(e/'check_ld_annuli_refine.py')],'ld-annuli-refine.log')
ref=json.loads((e/'ld-annuli-refine.json').read_text())[-1];previous=json.loads((e/'ld-annuli.json').read_text())[-1]
np.testing.assert_allclose(ref['values'],previous['values'],rtol=1e-7,atol=1e-7)
p=dict(t0=.1,u0=.03,tE=1.,alpha=-.08,rho=.003,q=.01,s=1.2,g1=.011,g2=-.005,g3=.009,lom_szs=.7,lom_ar=1.3)
data={'params':p,'times':np.linspace(-.2,.6,13).tolist(),'values':ref['values'],'radial_nodes':1024,'previous_nodes':512,'max_refinement_relative_change':float(np.max(np.abs(np.array(ref['values'])-previous['values'])/np.array(ref['values']))),'uniform_disc_tol':1e-10,'method':'VBMicrolensing BinaryMag uniform discs, Gauss-Legendre integration of LD annulus identity; all 13 epochs retained','reproducer':'evidence/algebraic_lom_20261019/check_ld_annuli_refine.py'}
(r/'tests/data/algebraic_boundary/orbit_ld_reference.json').write_text(json.dumps(data,indent=2)+'\n')
run([python,'-B','evidence/default_api_route_audit_20261019/run_tests.py','tests/regression/test_algebraic_boundary_orbit.py','tests/regression/test_terrestrial_parallax.py','tests/jax_ir/test_time_limit.py'],'targeted-pass.log')
run([str(e/'orbit_bench')],'orbit-timing.json')
run([python,'-B',str(e/'benchmark.py')],'benchmark.log')
run(['ctest','--test-dir','build-point-selector','--output-on-failure'],'ctest-final.log')
run([python,'-B','evidence/default_api_route_audit_20261019/run_tests.py','tests/regression','tests/jax_ir'],'full-tests-final.log')
(e/'finished.json').write_text(json.dumps({'completed':True,'all_stages_passed':True},indent=2))
print('ALL COMPLETE',flush=True)
