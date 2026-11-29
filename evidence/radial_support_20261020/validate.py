from pathlib import Path
import subprocess,sys,os,json,hashlib
r=Path.cwd();e=r/'evidence/radial_support_20261020';os.sched_setaffinity(0,{0})
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='true',TMPDIR=str(e))
paths=list(json.loads((e/'before.json').read_text())['source_sha256'])+['src/lcbinint/magnification/algebraic_boundary/exact_radial_support.hpp','src/lcbinint/magnification/algebraic_boundary/radial_support_seeds.hpp']
def source_hashes():return {p:hashlib.sha256((r/p).read_bytes()).hexdigest() for p in paths}
initial=source_hashes();native=r/'build-point-selector/_lcbinint.cpython-310-x86_64-linux-gnu.so';native_hash=hashlib.sha256(native.read_bytes()).hexdigest()
(e/'source.json').write_text(json.dumps({'repository':str(r),'source_sha256':initial,'native_sha256':native_hash,'baseline_native_sha256':json.loads((e/'before.json').read_text())['native_sha256']},indent=2)+'\n')
def run(command,log):
 print('START',log,flush=True)
 with (e/log).open('w') as f:subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,check=True)
 print('PASS',log,flush=True)
 (e/'validation-progress.json').write_text(json.dumps({'last_pass':log},indent=2)+'\n')
run(['ctest','--test-dir','build-point-selector','--output-on-failure'],'ctest-final.log')
run([sys.executable,'-B',str(e/'compare.py')],'comparison2.log')
run(['c++','-std=gnu++17','-O3','-DNDEBUG','-I','src',str(e/'exact_tests.cpp'),'-o',str(e/'exact_tests_final'),'-lquadmath'],'exact-build.log')
run([str(e/'exact_tests_final')],'exact-tests-final.log')
run(['c++','-std=gnu++17','-O3','-DNDEBUG','-I','src',str(e/'zero_coefficient_probe.cpp'),'-o',str(e/'zero_probe_final'),'-lquadmath'],'zero-build.log')
run([str(e/'zero_probe_final')],'zero-after.log')
run(['c++','-std=gnu++17','-O3','-DNDEBUG','-I','src',str(e/'final_seed_probe.cpp'),'-o',str(e/'final_seed_probe'),'-lquadmath'],'seed-build.log')
run([str(e/'final_seed_probe')],'seed-final.log')
link=['-L/home/nunota/.miniconda3/envs/myenv/lib','-Wl,-rpath,/home/nunota/.miniconda3/envs/myenv/lib','-lgsl','-lgslcblas','-lquadmath','-fopenmp']
run(['c++','-std=gnu++17','-O3','-DNDEBUG','-I','src','evidence/source_root_clearance_20261020/seed_geometry_probe.cpp','-Wl,--start-group','build-point-selector/liblcbinint_lightcurve.a','build-point-selector/liblcbinint_magnification.a','build-point-selector/liblcbinint_fused_gradient.a','-Wl,--end-group','-o',str(e/'geometry_probe'),*link],'geometry-build.log')
run([str(e/'geometry_probe')],'full-builds.log')
run([sys.executable,'-B',str(e/'accuracy_gate.py')],'accuracy-gate.log')
run([sys.executable,'-B',str(e/'prepare_coverage.py')],'gradient-coverage.log')
run([sys.executable,'-B',str(e/'changed_epoch_gradient.py')],'changed-epoch-gradient.log')
run([sys.executable,'-B','evidence/default_api_route_audit_20261019/run_tests.py','tests/regression','tests/jax_ir'],'full-tests.log')
run([sys.executable,'-B',str(e/'routing.py')],'routing.log')
assert source_hashes()==initial,'source changed during validation'
assert hashlib.sha256(native.read_bytes()).hexdigest()==native_hash,'native changed during validation'
(e/'verified.json').write_text(json.dumps({'all_passed':True,'source_unchanged':True},indent=2)+'\n')
print('ALL PASS',flush=True)
