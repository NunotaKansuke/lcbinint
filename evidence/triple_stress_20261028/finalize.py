import json,subprocess,sys,shutil,hashlib,tarfile,datetime,collections
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent.parent
source=['src/lcbinint/magnification/algebraic_boundary/triple/'+f for f in ['patterson_stream.hpp','radial_events.hpp','shape_transport.hpp']]
test='tests/regression/test_triple_endpoint_promotion.py'
patch=subprocess.check_output(['git','diff','--binary','--',*source],cwd=R)
extra=subprocess.run(['git','diff','--no-index','--','/dev/null',test],cwd=R,capture_output=True)
assert extra.returncode==1
(P/'task-only.patch').write_bytes(patch+extra.stdout)
subprocess.run(['git','apply','--reverse','--check',str(P/'task-only.patch')],cwd=R,check=True)
subprocess.run(['git','diff','--check'],cwd=R,check=True)
for name in source+[test]:
 dest=P/'source-snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(R/name,dest)
if not(P/'final-package/lcbinint').exists():shutil.copytree(R/'build-triple-native/lcbinint',P/'final-package/lcbinint')
checks=dict(timing_bad_status=0,timing_invalid_gradients=0,timing_route_mismatches=0)
for f in (P/'timing-rows').glob('*.json'):
 assert not f.name.endswith('.failed.json'),f
 z=json.loads(f.read_text())
 for e,d in z['engines'].items():
  if e in ['SinglePoly','MultiPoly','NoPoly']:continue
  for x in [d['first'],d['diagnostic']]+d['samples']+d['changed_samples']:
   o=x['output'];checks['timing_bad_status']+=sum(v!=0 for v in o['status'])
   if e in ['gradient','before_gradient']:checks['timing_invalid_gradients']+=sum(not v for v in o['gradient_valid'])
 a=z['engines']['value']['diagnostic']['output']['routes'];b=z['engines']['gradient']['diagnostic']['output']['routes'];checks['timing_route_mismatches']+=sum(x!=y for x,y in zip(a,b))
assert not any(checks.values()),checks
(P/'timing-reliability.json').write_text(json.dumps(checks,indent=2))
for script in ['summarize_fixed.py','timing_summary.py','provenance_final.py','write_report.py']:
 subprocess.run([sys.executable,str(P/script)],check=True)
s=json.loads((P/'fixed-summary.json').read_text());assert s['conditions']==192 and not any(s[k]for k in ['failures','bad_status','invalid_gradients','above_requested'])
status=json.loads((P/'timing-status.json').read_text());assert status['status']=='COMPLETE'and len(status['rows'])==48 and not status['failures']
assert len(json.loads((P/'final-profile-summary.json').read_text()))==8
skip={'baseline-build','before-package','final-package','debug-include','compiler-tmp','__pycache__'}
allowed={'.py','.json','.log','.md','.patch','.hpp','.cpp','.input','.txt','.csv','.stacks','.report'}
files=[]
for f in sorted(P.rglob('*')):
 rel=f.relative_to(P)
 if f.is_symlink()or not f.is_file()or any(x in skip for x in rel.parts):continue
 if f.name in ['artifact-manifest.json','AUDIT_STATUS.json','finalize.log']:continue
 if f.suffix in allowed:files.append(f)
manifest={str(f.relative_to(P)):hashlib.sha256(f.read_bytes()).hexdigest()for f in files}
archive=P/'validation-artifacts.tar.gz'
with tarfile.open(archive,'w:gz',compresslevel=6)as tar:
 for f in files:tar.add(f,arcname=str(f.relative_to(P)),recursive=False)
with tarfile.open(archive,'r:gz')as tar:
 assert set(tar.getnames())==set(manifest)
 for member in tar:
  assert hashlib.sha256(tar.extractfile(member).read()).hexdigest()==manifest[member.name]
(P/'artifact-manifest.json').write_text(json.dumps(dict(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),archive_bytes=archive.stat().st_size,files=manifest),indent=2))
(P/'AUDIT_STATUS.json').write_text(json.dumps(dict(state='COMPLETE_BOUNDED_AUDIT',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),generation='COMPLETE',artifacts='COMPLETE_AND_HASH_VERIFIED',diagnostics='PASS_AT_RTOL_1E3_AND_1E4',scientific_scope='Finite static native triple matrix only; strict1e-6 budget refusals retained',committed=False),indent=2))
print('Final report, scoped patch, provenance, portable archive verified:',len(files),'files,',archive.stat().st_size,'bytes')
