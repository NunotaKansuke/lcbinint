from pathlib import Path
import json,hashlib,subprocess,platform,time
P=Path(__file__).resolve().parent;ROOT=P.parents[1]
status=json.loads((P/'status.json').read_text());assert status['finished'] and status['completed_conditions']==180 and not status['failed']
summary=json.loads((P/'summary.json').read_text());assert summary['measurement_complete']
digest=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
roots={'microlux':Path('/rogue1_8/nunota/microlux'),'microjax':Path('/rogue1_8/nunota/microjax'),'autodiff_vbm':Path('/rogue1_8/nunota/moasarc-ecosystem/integration/autodiff-vbm')}
old=json.loads((ROOT/'evidence/kb230598_no_lom_api_20261018/external-provenance.json').read_text());external={}
for lib,root in roots.items():
 entry=old[lib];files=entry['source_and_native_sha256'];actual={name:digest(root/name) for name in files};external[lib]={'root':str(root),'head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),'source_and_native_sha256':actual,'unchanged_from_previous_comparison':actual==files};assert actual==files,(lib,'external files changed')
(P/'external-provenance.json').write_text(json.dumps(external,indent=2)+'\n')
expected=json.loads((P/'inputs.json').read_text())['lcbinint_native_sha256'];native=ROOT/'build-point-selector/lcbinint/_lcbinint.cpython-310-x86_64-linux-gnu.so';assert digest(native)==expected
modules={}
for p in (P/'shards').glob('*/provenance.json'):
 pr=json.loads(p.read_text());assert pr['native_lc_sha256']==expected
 for name,entry in pr['loaded_modules'].items():
  assert digest(entry['path'])==entry['sha256'],entry['path'];modules[entry['path']]=entry['sha256']
(P/'provenance_checks.json').write_text(json.dumps({'native_matches_tested_build':True,'loaded_module_files_unchanged':len(modules),'external_source_native_files_unchanged':sum(len(x['source_and_native_sha256']) for x in external.values()),'head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),'branch':subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),'platform':platform.platform(),'checked_unix':time.time()},indent=2)+'\n')
(P/'completion.json').write_text(json.dumps({'measurement_complete':True,'analysis_complete':True,'conditions':180,'repetitions':9,'datasets':18,'epochs':77843,'common_finite_datasets':len(summary['common_finite_datasets']),'scientific_accuracy_certified':False,'production_code_changed':False,'shared_environment_changed':False},indent=2)+'\n')
(P/'SHA256SUMS').write_text(''.join(digest(p)+'  '+str(p.relative_to(P))+'\n' for p in sorted(P.rglob('*')) if p.is_file() and p.name!='SHA256SUMS' and not any(part in {'cache','mpl','__pycache__'} for part in p.relative_to(P).parts)))
print('finalized',flush=True)
