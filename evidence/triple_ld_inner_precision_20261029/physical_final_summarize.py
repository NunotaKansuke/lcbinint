import json,hashlib,collections
from pathlib import Path
D=Path(__file__).resolve().parent;P=D.parent/'triple_local_chart_followup_20261029';O=D.parent/'triple_event_precision_20261029'
identity=hashlib.sha256((D/'physical-final-package/lcbinint/_lcbinint.cpython-310-x86_64-linux-gnu.so').read_bytes()).hexdigest();status=json.loads((P/'ld-physical-final-status.json').read_text());assert status['completed']==status['total']==3712 and status['state']=='COMPLETE' and status['native_sha256']==identity
native={};cases={};counts=collections.Counter();regressions=[];recovered=[]
for f in (P/'ld-physical-final-rows').glob('*.json'):
 r=json.loads(f.read_text());assert r['native_sha256']==identity
 i=r['case']+dict(main=0,followup=1768,holdout=1800)[r['group']];native[i,r['engine']]=r;counts[r['engine']+':'+r['classification']]+=1
 old=json.loads((P/'pole-accepted-rows'/f.name).read_text());assert old['input_sha256']==r['input_sha256']
 if old['classification']=='ok' and r['classification']!='ok':regressions.append(f.name)
 if old['classification']!='ok' and r['classification']=='ok':recovered.append(f.name)
 inp=(O/'inputs'if r['group']=='main'else O/'followup/inputs'if r['group']=='followup'else P/'holdout/inputs')/f"{r['case']:04d}.json";cases[i]=json.loads(inp.read_text())
for i in range(24):
 c=json.loads((D.parent/'triple_component_completion_20261029/holdout/inputs'/f'{i:04d}.json').read_text());cases[1856+i]=c
 for e in ['value','gradient']:
  r=json.loads((D/'physical-final-extra-rows'/f'{i:04d}-{e}.json').read_text());assert r['native_sha256']==identity;native[1856+i,e]=r;counts[e+':'+r['classification']]+=1
comparisons=[]
def add(i,j,vs,source):
 for e in ['value','gradient']:
  r=native[i,e];assert r['classification']=='ok'
  error=max(abs(r['mu'][j]/v-1)for v in vs)/cases[i]['rtol'];comparisons.append(dict(case=i,index=j,engine=e,native=r['mu'][j],references=vs,error_over_requested=error,source=source))
for q in json.loads((P/'qualified-comparisons.json').read_text()):
 r=native[q['case'],q['engine']];error=max(abs(r['mu'][q['index']]/v-1)for v in q['reference_values'])/cases[q['case']]['rtol'];comparisons.append(dict(case=q['case'],index=q['index'],engine=q['engine'],native=r['mu'][q['index']],references=q['reference_values'],error_over_requested=error,source=q['reference_source']))
for i in [439,499]:
 ref=json.loads((D/f'{i:04d}-green.json').read_text())
 for j in range(5):
  vs=[float(a['mu'])for a in ref['values']if a['index']==j and a['nodes']>=64];assert len(vs)==2 and max(vs)/min(vs)-1<1e-10;add(i,j,vs,'independent 70-digit Green contour, 64/128 boundary samples')
refs=json.loads((D.parent/'triple_component_completion_20261029/holdout/independent-green.json').read_text())
for i in range(0,24,3):
 vs=[float(r['mu'])for r in refs if r['case']==i];assert len(vs)==2 and max(vs)/min(vs)-1<1e-10;add(1856+i,2,vs,'independent 70-digit Green contour heldout center, 64/128 samples')
(D/'qualified-comparisons.json').write_text(json.dumps(comparisons,indent=2))
inv=json.loads((D/'physical-final-invariants.json').read_text());assert len(inv)==170 and all(r['native_sha256']==identity for r in inv);checks=[v for r in inv for v in r.get('checks',{}).values()]
grad=json.loads((D/'physical-final-gradient-comparison.json').read_text());new=json.loads((D/'physical-final-independent-comparison.json').read_text());assert grad['native_sha256']==new['native_sha256']==identity
out=dict(native_sha256=identity,conditions=len(cases),epochs=sum(len(c['epochs'])for c in cases.values()),counts=counts,recovered=recovered,classification_regressions=regressions,value_comparisons=len(comparisons),value_exceedances=[r for r in comparisons if r['error_over_requested']>1],maximum_error_over_requested=max(r['error_over_requested']for r in comparisons),independent_tangents=sum(len(r['rows'])for r in grad['rows'])+sum(len(r['gradients'])for r in new['rows']),maximum_scaled_independent_tangent=max([a['scaled_error']for r in grad['rows']for a in r['rows']]+[a['scaled_error']for r in new['rows']for a in r['gradients']]),invariant_curves=len(inv),invariant_checks=len(checks),invariant_errors=[r for r in inv if'error'in r],invariant_exceedances=[r for r in checks if r['value_relative']>1e-4 or r['gradient_scaled']>1e-4],maximum_scaled_invariant_gradient=max(r['gradient_scaled']for r in checks),maximum_worker_rss_kib=max(r.get('max_rss_kib',0)for r in native.values()),cpp_tests=34,target_python_tests=260)
(D/'SUMMARY.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
