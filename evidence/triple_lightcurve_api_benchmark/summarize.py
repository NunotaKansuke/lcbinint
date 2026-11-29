import json,statistics,hashlib,subprocess
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent;R=P.parent.parent
d=json.loads((P/'results.json').read_text());summary=[]
lines=['# Triple public lightcurve API benchmark','',d['protocol'],'','Times below are milliseconds per complete lightcurve, not per epoch. VBM columns are values only. lcbinint gradient columns include 10 physical lightcurve parameter derivatives. Every engine/condition runs in a fresh subprocess, so the first API call does not inherit another engine\'s thread-local caches. Imports are excluded. Constructors are separately recorded; cold total is constructor plus first API. No native source changes were made.','','| track | N | LD | rtol | SinglePoly warm | MultiPoly warm | NoPoly warm | value warm | gradient warm | value cold total | gradient cold total | value routes |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|']
for row in d['rows']:
 c=row['condition'];e=row['engines'];s=dict(condition=c,engines={})
 for k,v in e.items():
  out=v['output'];s['engines'][k]=dict(warm_ms=v['warm_median_ms'],cold_total_ms=v['cold_total_ms'],constructor_ms=v['constructor_ms'],changed_geometry_ms=v['changed_geometry_ms'])
  if 'routes' in out:
   vals,cnts=np.unique(out['routes'],return_counts=True);s['engines'][k]['routes']={str(a):int(b) for a,b in zip(vals,cnts)}
   s['engines'][k]['nonzero_status']=int(np.count_nonzero(out['status']))
   if k=='gradient':s['engines'][k]['invalid_gradient']=int(np.count_nonzero(np.logical_not(out['gradient_valid'])))
  refs={j:np.asarray(vv['output']['mu']) for j,vv in e.items() if j!=k}
  s['engines'][k]['max_relative_difference']={j:float(np.max(np.abs(np.asarray(out['mu'])-ref)/np.maximum(np.abs(ref),1e-300))) for j,ref in refs.items()}
 if 'value'in e and 'gradient'in e:s['gradient_added_percent']=100*(e['gradient']['warm_median_ms']/e['value']['warm_median_ms']-1)
 summary.append(s)
 def w(k):return f"{e[k]['warm_median_ms']:.2f}" if k in e else 'FAIL'
 def cold(k):return f"{e[k]['cold_total_ms']:.2f}"if k in e else 'FAIL'
 routes=s['engines'].get('value',{}).get('routes',{})
 lines.append(f"|{c['name']}|{c['n']}|{c['limb']}|{c['rtol']}|{w('SinglePoly')}|{w('MultiPoly')}|{w('NoPoly')}|{w('value')}|{w('gradient')}|{cold('value')}|{cold('gradient')}|{routes}|")
lines+=['','## Checks','',f"Completed conditions: {len(d['rows'])}; process failures: {len(d['failures'])}.",'','Each physical track uses lenses (0, 1, -0.4+0.6i), normalized masses (0.72, 0.20, 0.08), and y=0.15. Public VBM coordinates shift the first lens to -0.2/0.92. The epochs and parameter convention are identical between libraries. contact: x=.04..16, rho=.075; large: x=-.1..35, rho=.3; mixed: x=-.5..1.1, rho=.03. N=33/129 uniformly spaced epochs. Relative tolerances 1e-3/1e-4; absolute tolerance zero; LD is linear coefficient0/.5.','','Both current lcbinint triple algebraic value and gradient APIs integrate every positive-radius epoch (method7); the algebraic_auto name does not connect the ordinary caustic/point/hex router. The measured paths do not perform the standard caustic-polyline construction. This is an API integration baseline, not the requested fully routed caustic-inclusive pipeline comparison. VBM TripleLightCurve calls SetLensGeometry and MultiMag2 normally; with Tol=0 its corrquad<Tol point gate cannot pass. This relative-only contract is intentionally kept from previous tests and is not VBM default Tol.','','Cold versus warm differences are total API differences, not a standalone measurement of caustic construction cost. A changed geometry call uses s=1.0001 for all engines. Those times are single samples; no speedup confidence interval is claimed. Imports, compilation and I/O are outside timing. CPU frequency and unrelated load are uncontrolled; engine ordering is fixed and processes sequential.','','Value discrepancies are cross-engine diagnostics, not an independent truth certificate. Invalid/nonconverged cases are retained in summary.json. Gradients were checked for finite output and diagnostic flags only in this campaign; no new finite-difference accuracy certification.']
(P/'summary.json').write_text(json.dumps(dict(status=d['status'],rows=summary,failures=d['failures']),indent=2)+'\n');(P/'REPORT.md').write_text('\n'.join(lines)+'\n')
print('conditions',len(summary),'failures',len(d['failures']))
for k in ['value','gradient']:
 print(k,'bad statuses',sum(r['engines'].get(k,{}).get('nonzero_status',0) for r in summary))
