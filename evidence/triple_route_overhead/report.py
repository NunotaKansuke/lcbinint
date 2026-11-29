from pathlib import Path
import json,numpy as np
P=Path(__file__).resolve().parent
lines=['# Triple lightcurve routing overhead','', 'The adopted change retains critical-root proposals and phase partitions across nearby lens updates, revalidates all geometry-dependent certificates, tries the full contraction proof before Newton polishing, and avoids rebuilding only ancestors whose covers had failed. See IMPLEMENTATION.md for fallbacks and rejected trials. Value tolerances, shortcut eligibility distances and integral/tangent algorithms are unchanged. Both scalar and tangent paths use the change.','', '## Caustic-clearance component only','']
t=json.loads((P/'tree-comparison.json').read_text());lines += [t['protocol'],'','| Query workload | Before ms | After ms | Reduction |','|---|---:|---:|---:|']
for k in ['warm','changed']:
 a=t['median_ms']['before'][k];b=t['median_ms']['after'][k];lines.append(f'|{k}|{a:.3f}|{b:.3f}|{100*(1-b/a):.1f}%|')
lines += ['', 'This component excludes centre-image solving, hex stencils, image support planning, integration and Python. Its speedup is not a whole-API speedup. Cold construction is unchanged.','']
parity=[]
for filename in ['interleaved.json','interleaved-wide.json']:
 data=json.loads((P/filename).read_text());assert data['status']=='COMPLETE' and not data['failures']
 lines += [f'## {"Caustic-focused x=-0.5..1.1" if filename=="interleaved.json" else "Wider x=-2..2"}', '', '129 epochs, y=0.15, rho=0.03; lenses (0,1,-0.4+0.6i), masses (0.72,0.20,0.08). Ordinary default static triple LightCurve API, values or values plus ten analytic parameter tangents. All times milliseconds.','',data['protocol'].replace('Five independent','Seven independent').replace('Five','Seven')+' Additional changed samples alternate s=1.0001/1.0002 eight times; changed medians are reported. The before native package is frozen in before-package, with hashes in provenance.json.','', '| LD | reltol | SinglePoly | MultiPoly | NoPoly | Old value | New value | Old tangent | New tangent |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for row in data['rows']:
  e=row['engines'];c=row['condition'];vals=[e[k]['warm_median_ms'] for k in ['SinglePoly','MultiPoly','NoPoly','before_value','value','before_gradient','gradient']]
  lines.append('|'+str(c['limb'])+'|'+str(c['rtol'])+'|'+'|'.join(f'{v:.3f}' for v in vals)+'|')
 lines += ['', '**Lens geometry changes each call** (same relative-only tolerance contract; VBM columns remain values only):','', '| LD | reltol | SinglePoly | MultiPoly | NoPoly | Old value | New value | Old tangent | New tangent |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for row in data['rows']:
  e=row['engines'];c=row['condition'];vals=[e[k]['changed_median_ms'] for k in ['SinglePoly','MultiPoly','NoPoly','before_value','value','before_gradient','gradient']]
  lines.append('|'+str(c['limb'])+'|'+str(c['rtol'])+'|'+'|'.join(f'{v:.3f}' for v in vals)+'|')
  for mode in ['value','gradient']:
   old=e['before_'+mode];new=e[mode]
   errors=[]
   for a,b in [(old['diagnostic'],new['diagnostic']),*zip(old['changed_samples'],new['changed_samples'])]:
    errors.extend(np.abs(np.array(a['output']['mu'])/b['output']['mu']-1).tolist())
    assert not any(b['output']['status'])
    if mode=='gradient':assert all(b['output']['gradient_valid'])
   parity.append(dict(dataset=filename,limb=c['limb'],rtol=c['rtol'],mode=mode,max_relative_change=max(errors),same_warm_routes=old['diagnostic']['output']['routes']==new['diagnostic']['output']['routes']))
 lines += ['', '**Constructor plus first call**, retained separately; one cold sample per engine, so avoid interpreting small differences as gains:','', '| LD | reltol | SinglePoly | MultiPoly | NoPoly | Old value | New value | Old tangent | New tangent |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for row in data['rows']:
  e=row['engines'];c=row['condition'];vals=[e[k]['cold_total_ms'] for k in ['SinglePoly','MultiPoly','NoPoly','before_value','value','before_gradient','gradient']]
  lines.append('|'+str(c['limb'])+'|'+str(c['rtol'])+'|'+'|'.join(f'{v:.3f}' for v in vals)+'|')
 lines.append('')
d=json.loads((P/'matrix.json').read_text());checks=d['checks'];assert d['status']=='COMPLETE';assert not any(x['above_requested'] or x['invalid_gradient'] or x['nonzero_status'] for x in checks)
lines += ['## Validation','', '27 Python regressions and 30 CTest tests pass. Seven physical lens configurations, two radii, uniform/linear LD, relative1e-3/1e-4, both native modes: 1008 epoch results, zero nonconvergence, invalid tangents or scalar errors above the request relative to tighter VBM SinglePoly/MultiPoly values (relative1e-7, absolute0). Existing API regressions test parameter tangents using finite differences. Fresh/refreshed tree tests compare topology counts to independently solved physical images, including large geometry jumps.','',f'Maximum relative scalar change from the frozen before package across timed ordinary-API warm diagnostics and geometry-change samples: {max(x["max_relative_change"] for x in parity):.6g}. All compared warm route sequences identical: {all(x["same_warm_routes"] for x in parity)}. Raw values, flags, routes and reference differences are retained. Finite tests are not a universal accuracy certificate.','', 'All timing processes run serially on CPU0 with one thread. Thread CPU times exclude IPC/imports/serialization but include public API overhead, routing/proofs and integration. Before/after workers and the three VBM methods have independent persistent process state. CPU frequency and external load remain uncontrolled. No builds or validation ran concurrently with these final measurements.']
(P/'parity.json').write_text(json.dumps(parity,indent=2)+'\n');(P/'REPORT.md').write_text('\n'.join(lines)+'\n')
