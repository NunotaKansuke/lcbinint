"""Trace adaptive error drivers and work; truth is used only after the run."""
import os,json,time,statistics,hashlib
from pathlib import Path
from .probe_build import activate

def main():
 n=activate()._lcbinint;root=Path('tests/diagnostics/results/recal2026');out=root/'adaptive-cost-decomposition-v2'
 source=json.loads((root/'adaptive-shared-flux-audit-v5/summary.json').read_text())['rows']
 source.sort(key=lambda r:(r['tolerance'],r['c'],tuple(r['input'][k] for k in ['s','q','x','y','rho'])))
 os.environ.pop('LCBININT_DIAGNOSTIC_INTERIOR_BLOCKS',None)
 rows=[]
 def call(r):
  i=r['input'];return n.binary_adaptive_flux(i['x'],i['y'],s=i['s'],q=1/i['q'],rho=i['rho'],limb_darkening=n.LimbDarkening(r['c'],0),initial_bins=16,max_bins=512,absolute_tolerance=r['tolerance'])
 os.environ.pop('LCBININT_DIAGNOSTIC_ADAPTIVE_COST_TRACE',None)
 bases=[call(r) for r in source]
 for r,base in zip(source,bases):
  os.environ['LCBININT_DIAGNOSTIC_ADAPTIVE_COST_TRACE']='1';start=time.perf_counter();got=call(r);elapsed=time.perf_counter()-start
  for key in ['magnification','error_indicator','new_lattice_maps','reused_lattice_maps','history','components','estimated_target_met']:
   assert got[key]==base[key],(key,r['input'],r['c'])
  assert len(got['history'])==len(got['history_magnification'])
  errors=[abs(v-r['reference']) for v in got['history_magnification']]
  first=next((j for j,e in enumerate(errors) if e<=r['tolerance']),None)
  stable=next((j for j in range(len(errors)) if all(e<=r['tolerance'] for e in errors[j:])),None)
  trials=got['cost_trials'];total_time=sum(v[4] for v in trials)
  after_time=sum(v[4] for v in trials if stable is not None and v[0]>=stable)
  excess_maps=got['new_lattice_maps']-got['history'][stable][2] if stable is not None else None
  before_components=[v for v in got['cost_components'] if stable is not None and v[0]==stable]
  indicator_parts=dict(inner_signed=sum(abs(v[4]) for v in before_components),outer_signed=sum(abs(v[5]) for v in before_components),inner_remainder=sum(v[6] for v in before_components),outer_remainder=sum(v[7] for v in before_components),short_guard=sum(v[8] for v in before_components))
  endpoints=sum(v[11] for v in got['cost_components'] if v[0]==0);cells=sum(v[10] for v in got['cost_components'] if v[0]==0)
  rows.append(dict(input=r['input'],c=r['c'],tolerance=r['tolerance'],reference=r['reference'],elapsed=elapsed,actual_errors=errors,first_passing_stage=first,first_stable_passing_stage=stable,transient_pass=first!=stable,refinement_seconds=total_time,refinement_seconds_after_truth_pass=after_time,new_maps_after_truth_pass=excess_maps,initial_endpoint_cell_fraction=endpoints/cells if cells else None,parts_at_truth_pass=indicator_parts,**got))
 (out/'traces.json').write_text(json.dumps(dict(rows=rows),indent=2))
 summaries=[]
 for tol in [1e-3,1e-4]:
  for c in [0,.5,1]:
   rs=[r for r in rows if r['c']==c and r['tolerance']==tol];parts={k:sum(r['parts_at_truth_pass'][k] for r in rs) for k in rs[0]['parts_at_truth_pass']}
   seconds=sum(r['refinement_seconds'] for r in rs);excess=sum(r['refinement_seconds_after_truth_pass'] for r in rs);maps=sum(r['new_lattice_maps'] for r in rs)
   entry=dict(tolerance=tol,c=c,count=len(rs),final_actual_pass=sum(r['actual_errors'][-1]<=tol for r in rs),trace_matches_baseline=True,passes_initial=sum(r['first_stable_passing_stage']==0 for r in rs),extra_steps_after_truth_pass=sum(len(r['history'])-1-r['first_stable_passing_stage'] for r in rs if r['first_stable_passing_stage'] is not None),all_steps=sum(r['component_refinements'] for r in rs),transient_passes=sum(r['transient_pass'] for r in rs),new_maps=maps,extra_maps_after_truth_pass=sum(r['new_maps_after_truth_pass'] or 0 for r in rs),trial_seconds=seconds,trial_seconds_after_truth_pass=excess,excess_trial_time_fraction=excess/seconds if seconds else 0,trial_time_fraction=sum(r['refinement_seconds'] for r in rs)/sum(r['elapsed'] for r in rs),parts_at_truth_pass=parts,initial_endpoint_cell_fraction_median=statistics.median(r['initial_endpoint_cell_fraction'] for r in rs))
   summaries.append(entry);print(json.dumps(entry),flush=True)
 # Instrumentation overhead: matched alternating batches after numerical audit.
 timings={m:[] for m in ['off','on']}
 for repeat in range(5):
  for mode in (['off','on'] if repeat%2==0 else ['on','off']):
   if mode=='on':os.environ['LCBININT_DIAGNOSTIC_ADAPTIVE_COST_TRACE']='1'
   else:os.environ.pop('LCBININT_DIAGNOSTIC_ADAPTIVE_COST_TRACE',None)
   start=time.perf_counter()
   for r in source:call(r)
   timings[mode].append(time.perf_counter()-start)
 med={k:statistics.median(v) for k,v in timings.items()}
 result=dict(groups=summaries,trace_overhead_samples=timings,trace_overhead_medians=med,trace_overhead_ratio=med['on']/med['off'],native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),scope='Default adaptive baseline, no interior grouping. Reference-informed stable passing stage is retrospective, not an operational stopping rule. Parts include signed magnitudes before cancellation and cannot be summed as acceptance error.')
 (out/'summary.json').write_text(json.dumps(result,indent=2));print('OVERHEAD',result['trace_overhead_ratio'],flush=True)
if __name__=='__main__':main()
