from pathlib import Path
import subprocess,sys,os,json,hashlib
r=Path.cwd();e=r/'evidence/local_seed_design_20261020';os.sched_setaffinity(0,{0})
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='true',TMPDIR=str(e))
manifest=json.loads((e/'shared-source.json').read_text())
def hashes():return {p:hashlib.sha256((r/p).read_bytes()).hexdigest() for p in manifest['source_sha256']}
assert hashes()==manifest['source_sha256']
assert hashlib.sha256((r/'build-point-selector/_lcbinint.cpython-310-x86_64-linux-gnu.so').read_bytes()).hexdigest()==manifest['native_sha256']
def run(cmd,log):
 print('START',log,flush=True)
 with (e/log).open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
 print('PASS',log,flush=True)
 (e/'verification-progress.json').write_text(json.dumps({'last_pass':log,'source_unchanged':hashes()==manifest['source_sha256']},indent=2))
link=['-L/home/nunota/.miniconda3/envs/myenv/lib','-Wl,-rpath,/home/nunota/.miniconda3/envs/myenv/lib','-lgsl','-lgslcblas','-lquadmath','-fopenmp']
run(['c++','-std=gnu++17','-O3','-DNDEBUG','-I','src',str(e/'thin_probe.cpp'),'build-point-selector/liblcbinint_magnification.a','-o',str(e/'thin_probe'),*link],'thin-build.log')
run([str(e/'thin_probe')],'thin.log')
run(['c++','-std=gnu++17','-O3','-DNDEBUG','-I','src','evidence/source_root_clearance_20261020/seed_geometry_probe.cpp','-Wl,--start-group','build-point-selector/liblcbinint_lightcurve.a','build-point-selector/liblcbinint_magnification.a','build-point-selector/liblcbinint_fused_gradient.a','-Wl,--end-group','-o',str(e/'geometry_probe'),*link],'geometry-build.log')
run([str(e/'geometry_probe')],'full-builds-shared.log')
run([sys.executable,'-B',str(e/'accuracy_gate.py')],'accuracy-gate.log')
run([sys.executable,'-B',str(e/'changed_epoch_gradient.py')],'changed-epoch-gradient.log')
run([sys.executable,'-B','evidence/default_api_route_audit_20261019/run_tests.py','tests/regression','tests/jax_ir'],'full-tests.log')
assert hashes()==manifest['source_sha256']
(e/'verified.json').write_text(json.dumps({'all_passed':True,'source_unchanged':True},indent=2)+'\n')
print('ALL PASS',flush=True)
