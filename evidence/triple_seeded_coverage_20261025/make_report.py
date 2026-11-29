from pathlib import Path
import json,statistics,csv
P=Path(__file__).resolve().parent;rows=json.loads((P/'summary.json').read_text())['rows'];paired=json.loads((P/'paired-stream.json').read_text());g=json.loads((P/'paired.json').read_text());refs={(z['case'],z['limb']):z['result']['samples'][-1] for z in g['references']}
for z in g['rows']:
 v=z['after']['samples'][-1];r=refs[z['case'],z['limb']];error=abs(v['mu']-r['mu']);assert v['converged'] and error<=z['rtol']*r['mu'] and error<=v['error_estimate']+r['error_estimate']
assert paired['status']=='PASS' and len(paired['pairs'])==1152
s=dict(paired_conditions=len(paired['rows']),pairs=len(paired['pairs']),median_speedup=statistics.median(z['median_pair_speedup'] for z in paired['rows']),minimum_speedup=min(z['median_pair_speedup'] for z in paired['rows']),maximum_speedup=max(z['median_pair_speedup'] for z in paired['rows']),grazing_conditions=len(g['rows']),grazing_all_within_requested_and_reported_error=True,grazing_median_speedup=statistics.median(z['before']['median_seconds']/z['after']['median_seconds'] for z in g['rows']))
(P/'paired-summary.json').write_text(json.dumps(s,indent=2)+'\n')
with (P/'paired-summary.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=paired['rows'][0]);w.writeheader();w.writerows(paired['rows'])
lines=['# Algebraic work reduction: all three VBM methods','', 'Milliseconds, medians across the same eight distinct source coordinates after geometry warmup; C++ kernel timer, atol=0. Full method settings, actual error checks, failures, paired before/after timings and source provenance are in REPORT.md. Before is the immediately preceding pair-transport/work-reuse optimization implementation.','']
for tol in [.001,.0001]:
 for u in [0.,.5]:
  lines.extend([f'## rtol={tol:g}, '+('uniform' if u==0 else 'LD u=0.5'),'', '| Configuration | Before | Algebraic | Singlepoly | Multipoly | Nopoly |','|---|---:|---:|---:|---:|---:|'])
  for c in ['regular','contact','large','asymmetric','planet','far','contact_rotated','collinear','symmetric']:
   vals=[next(z for z in rows if z['case']==c and z['engine']==e and z['rtol']==tol and z['limb']==u and z['route']==int(u!=0) and z['mode']=='fresh') for e in ['before','algebraic','Singlepoly','Multipoly','Nopoly']];lines.append('| '+c+' | '+' | '.join(f"{v['median_ms']:.3f}" for v in vals)+' |')
  lines.append('')
lines.extend(['Nopoly has 16 nonfinite measured calls at the original exactly symmetric LD source, at both tolerances. Nearby fresh-coordinate values in this table are finite and within the requested tolerance. Failures are retained in summary.json.',''])
(P/'COMPARISON.md').write_text('\n'.join(lines))
print(s)
