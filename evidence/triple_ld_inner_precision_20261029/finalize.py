"""Freeze the final source closure, public wrappers, and completed raw runs."""
import sys,json,hashlib,subprocess,platform,socket,shutil,shlex
from pathlib import Path
D=Path(__file__).resolve().parent;P=D.parent/'triple_local_chart_followup_20261029';C=D.parent/'triple_component_completion_20261029';R=Path.cwd().resolve()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
old=json.loads((C/'PROVENANCE.json').read_text());files=set(old['source_hashes'])
for dependency in Path('build-triple-native/CMakeFiles').rglob('*.o.d'):
 for token in shlex.split(dependency.read_text().replace('\\\n',' ')):
  p=Path(token);p=p if p.is_absolute()else R/p
  try:rel=p.resolve().relative_to(R)
  except ValueError:continue
  if p.is_file()and not str(rel).startswith(('build-','evidence/')):files.add(str(rel))
hashes={p:sha(p)for p in sorted(files)}
for p in files:
 dst=D/'source-snapshot'/p;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
wrappers={}
for p in (D/'physical-final-package').rglob('*.py'):
 rel=p.relative_to(D/'physical-final-package');wrappers[str(rel)]=sha(p);dst=D/'wrapper-snapshot'/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
identity=sha(D/'physical-final-package/lcbinint/_lcbinint.cpython-310-x86_64-linux-gnu.so');assert identity==sha('build-triple-native/_lcbinint.cpython-310-x86_64-linux-gnu.so')=='863253398bab41c1d9fbc3018282234fbad67ad3ac57ad9d649ea9b32cb5f7df'
changed=[p for p,h in hashes.items()if h!=old['source_hashes'].get(p)]
assert set(changed)=={'src/lcbinint/magnification/algebraic_boundary/triple/patterson_stream.hpp','src/lcbinint/magnification/algebraic_boundary/triple/root_pair_angular.hpp'},changed
for tag in ['ld-inner-final','ld-factored-final','ld-physical-final']:
 shutil.copytree(P/(tag+'-rows'),D/'raw'/(tag+'-rows'),dirs_exist_ok=True);shutil.copy2(P/(tag+'-status.json'),D/'raw'/(tag+'-status.json'))
status=json.loads((P/'ld-physical-final-status.json').read_text());assert status['state']=='COMPLETE'and status['completed']==3712 and status['native_sha256']==identity
assert json.loads((D/'physical-final-extra-status.json').read_text())['state']=='COMPLETE'
tests=['tests/regression/test_triple_ld_radial_resolution.py']
for p in tests:
 dst=D/'test-snapshot'/p;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
variants={p.name:sha(p/'lcbinint/_lcbinint.cpython-310-x86_64-linux-gnu.so')for p in D.iterdir()if p.is_dir()and(p/'lcbinint/_lcbinint.cpython-310-x86_64-linux-gnu.so').exists()}
prov=dict(base_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),branch=subprocess.check_output(['git','branch','--show-current'],text=True).strip(),host=socket.gethostname(),platform=platform.platform(),python=sys.version,compiler=old['compiler'],native_sha256=identity,baseline_native_sha256=old['native_sha256'],source_hashes=hashes,changed_sources=changed,wrapper_hashes=wrappers,test_hashes={p:sha(p)for p in tests},variants=variants,vbm_version=old['vbm_version'],vbm_native=old['vbm_native'],vbm_sha256=sha(old['vbm_native']),resource_budget=dict(cpu_max=8,ram_gib=16,threads_per_library=1,native_worker_address_space_gib=2,native_worker_cpu_seconds=60),build_flags={p.parent.name:p.read_text()for p in [Path('build-triple-native/CMakeFiles/lcbinint_magnification.dir/flags.make'),Path('build-triple-native/CMakeFiles/lcbinint_python.dir/flags.make')]},reused_reference_provenance={'path':str((C/'PROVENANCE.json').relative_to(R)),'sha256':sha(C/'PROVENANCE.json'),'archive_sha256':sha(C/'raw-evidence.tar.gz')},claim_limits=['1880 finite test conditions, not arbitrary geometry certification.','90 independent tangent checks at nine fixed centers; six small LD angular checks use tighter-native scalar finite differences.','gradient_valid does not certify a derivative error bound from a value tolerance.','Optional material-map compile modes retain their existing coefficient tangent contraction.'])
assert prov['vbm_sha256']==old['vbm_sha256']
(D/'PROVENANCE.json').write_text(json.dumps(prov,indent=2)+'\n')
patch=subprocess.check_output(['git','diff','--',*changed]);z=subprocess.run(['git','diff','--no-index','--','/dev/null',tests[0]],capture_output=True);assert z.returncode==1;patch+=z.stdout;(D/'source.patch').write_bytes(patch)
print(json.dumps(dict(native_sha256=identity,source_files=len(hashes),wrappers=len(wrappers),changed=changed),indent=2))
