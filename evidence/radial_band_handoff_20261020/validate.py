from pathlib import Path
import subprocess,sys,os,json,hashlib
r=Path.cwd();e=r/'evidence/radial_band_handoff_20261020';os.sched_setaffinity(0,{0})
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',JAX_PLATFORMS='cpu',JAX_ENABLE_X64='true',TMPDIR=str(e))
paths=list(dict.fromkeys(list(json.loads((r/'evidence/radial_support_20261020/source.json').read_text())['source_sha256'])+list(json.loads((e/'before.json').read_text())['source'])+['src/lcbinint/magnification/algebraic_boundary/'+p for p in ['radial_support_plan.hpp','radial_support_plan_types.hpp','bounded_radial_roots.hpp']]))
def source_hashes():return {p:hashlib.sha256((r/p).read_bytes()).hexdigest() for p in paths}
initial=source_hashes();native=r/'build-point-selector/_lcbinint.cpython-310-x86_64-linux-gnu.so';native_hash=hashlib.sha256(native.read_bytes()).hexdigest()
if '--checks-only' in sys.argv or '--finish-only' in sys.argv:
 previous=json.loads((e/'source.json').read_text())
 assert previous['source_sha256']==initial
 assert previous['native_sha256']==native_hash
inputs=['evidence/kb230598_api_comparison_20261018/inputs.json','evidence/kb230598_api_comparison_20261018/epochs.npz','evidence/kb230598_hmc_gradient_20261019/photometry.npz','evidence/algebraic_lom_profile_20261019/geometry.txt']
(e/'input-hashes.json').write_text(json.dumps({p:hashlib.sha256((r/p).read_bytes()).hexdigest() for p in inputs},indent=2)+'\n')
(e/'source.json').write_text(json.dumps({'repository':str(r),'source_sha256':initial,'native_sha256':native_hash,'baseline_native_sha256':json.loads((e/'before.json').read_text())['native']},indent=2)+'\n')
def run(command,log):
 print('START',log,flush=True)
 with (e/log).open('w') as f:subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,check=True)
 print('PASS',log,flush=True)
 (e/'validation-progress.json').write_text(json.dumps({'last_pass':log},indent=2)+'\n')
if '--checks-only' not in sys.argv and '--finish-only' not in sys.argv:
 run(['ctest','--test-dir','build-point-selector','--output-on-failure'],'ctest-final.log')
 run(['c++','-std=gnu++17','-O3','-DNDEBUG','-I','src',str(e/'plan_exact_gate.cpp'),'-o',str(e/'plan_exact_gate'),'-lquadmath'],'plan-exact-build-final.log')
 run([str(e/'plan_exact_gate')],'plan-exact-gate-final.log')
 run(['c++','-std=gnu++17','-O3','-DNDEBUG','-I','src',str(e/'bounded_root_gate.cpp'),'-o',str(e/'bounded_root_gate'),'-lquadmath'],'bounded-root-build-final.log')
 run([str(e/'bounded_root_gate')],'bounded-root-gate-final.log')
 run([sys.executable,'-B',str(e/'compare.py')],'comparison2.log')
 print('TIMING COMPLETE',flush=True)
 if '--timing-only' in sys.argv:sys.exit(0)
if '--finish-only' not in sys.argv:
 run(['c++','-std=gnu++17','-O3','-DNDEBUG','-I',str(e/'exact-plan-validated/final-source/src'),str(e/'archived_root_dump.cpp'),'-o',str(e/'archived_root_dump'),'-lquadmath'],'archived-root-build.log')
 run([str(e/'archived_root_dump')],'archived-root-boxes.txt')
 run(['c++','-std=gnu++17','-O3','-DNDEBUG','-I','src',str(e/'bounded_root_dump.cpp'),'-o',str(e/'bounded_root_dump'),'-lquadmath'],'bounded-root-dump-build.log')
 run([str(e/'bounded_root_dump')],'bounded-root-boxes.txt')
 assert (e/'archived-root-boxes.txt').read_bytes()==(e/'bounded-root-boxes.txt').read_bytes()
 print('PASS archived root boxes byte-identical',flush=True)
 run([sys.executable,'-B',str(e/'qvariant_gate.py'),'candidate'],'qvariant-gate.log')
 run([sys.executable,'-B',str(e/'accuracy_gate.py')],'accuracy-gate.log')
 run([sys.executable,'-B',str(e/'prepare_coverage.py')],'gradient-coverage.log')
 run([sys.executable,'-B',str(e/'changed_epoch_gradient.py')],'changed-epoch-gradient.log')
else:
 assert json.loads((e/'accuracy-gate.json').read_text())['passed']
 assert json.loads((e/'changed-epoch-gradient.json').read_text())['passed']
 assert json.loads((e/'qvariant-gate.json').read_text())['passed']
 assert native_hash in (e/'accuracy-gate.log').read_text()
 assert (e/'archived-root-boxes.txt').read_bytes()==(e/'bounded-root-boxes.txt').read_bytes()
 print('REUSE completed precision/gradient gates; source and native unchanged',flush=True)
run([sys.executable,'-B',str(e/'routing.py')],'routing.log')
run([sys.executable,'-B','evidence/default_api_route_audit_20261019/run_tests.py','tests/regression','tests/jax_ir'],'full-tests.log')
assert source_hashes()==initial,'source changed during validation'
assert hashlib.sha256(native.read_bytes()).hexdigest()==native_hash,'native changed during validation'
(e/'verified.json').write_text(json.dumps({'all_passed':True,'source_unchanged':True,'native_sha256':native_hash},indent=2)+'\n')
print('ALL PASS',flush=True)
