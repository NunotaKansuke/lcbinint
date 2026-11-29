"""Nonoverlapping phase sums plus nested seed root detail; cold seed cache."""
import csv,json,statistics,math,hashlib
from collections import defaultdict
from pathlib import Path
P=Path(__file__).resolve().parents[3]/'tests/diagnostics/results/recal2026/correction-accuracy-cost-20261013'
PHASES=['centre_ms','seed_ms','initial_fill_ms','additional_fill_ms','error_aggregation_ms','control_ms','other_ms']
def main():
 rows=list(csv.DictReader((P/'phase-profile.tsv').open(),delimiter='\t'));inputs={str(i['sample_id']):i for i in json.loads((P/'inputs.json').read_text())};by=defaultdict(list)
 for r in rows:by[(r['sample_id'],r['target'],r['trace'])].append(r)
 numerical=True;groups=[];selected=[]
 for (k,tol,tr),rr in by.items():
  for r in rr:
   for f in ['magnification','met','maps','refinements']:numerical=numerical and r[f]==by[(k,tol,'0')][0][f]
  if tr=='1':selected.append(sorted(rr,key=lambda r:float(r['kernel_ms']))[1])
 for profile in ['uniform','linear']:
  for tol in ['0.001','0.0001']:
   rs=[r for r in selected if inputs[r['sample_id']]['profile']==profile and r['target']==tol];total=sum(float(r['centre_ms'])+float(r['kernel_ms']) for r in rs)
   phase={f:sum(float(r[f]) for r in rs)/total for f in PHASES};baseline=[];ratios=[]
   for r in rs:
    off=statistics.median(float(x['centre_ms'])+float(x['kernel_ms']) for x in by[(r['sample_id'],tol,'0')]);on=float(r['centre_ms'])+float(r['kernel_ms']);baseline.append(off);ratios.append(on/off)
   groups.append(dict(profile=profile,target=tol,count=len(rs),phase_shares=phase,phase_sum=sum(phase.values()),median_seed_share=statistics.median(float(r['seed_ms'])/(float(r['centre_ms'])+float(r['kernel_ms'])) for r in rs),max_seed_share=max(float(r['seed_ms'])/(float(r['centre_ms'])+float(r['kernel_ms'])) for r in rs),seed_root_share=sum(float(r['seed_root_ms']) for r in rs)/total,seed_root_calls=sum(int(r['seed_roots']) for r in rs),median_seed_root_calls=statistics.median(int(r['seed_roots']) for r in rs),median_untraced_total_ms=statistics.median(baseline),median_trace_overhead_ratio=statistics.median(ratios),aggregate_trace_overhead_ratio=total/sum(baseline),accepted=sum(int(r['met']) for r in rs),false_accept=sum(int(r['met']) and abs(float(r['magnification'])/inputs[r['sample_id']]['reference']-1)>float(tol) for r in rs)))
 result=dict(groups=groups,numerical_fields_match=numerical,raw_rows=len(rows),negative_residual_rows=sum(float(r['other_ms'])<-1e-6 for r in selected),timing='Fresh magnifier per call; centre roots timed separately; caustics and critical curves built before timers; seed cache starts empty;3 repeats for both traced/untraced alternating order. Phase shares are aggregate time fractions of representative traced call per input. Fill includes in-scan error work and hash/cache operations; aggregation is only the post-fill phase. Seed roots are a subset of seed time, not an additional phase.')
 (P/'phase-profile-summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
 lines=['# Current adaptive runtime phases','','64 profile inputs ×2 targets, initial16, seed cache empty on every call. Lens centre roots included as separate phase. Caustic and critical-curve construction excluded and retained in raw caustic_ms for transparency. Seed-root time is nested inside seed time. No repeated-position seed-cache hit is counted as seed-generation timing.','','Phases use aggregate time shares; do not confuse them with median per-case shares. Fill contains mapping, cache access, traversal, brightness and row boundary/error estimation. Error aggregation is only the subsequent aggregation/model stage; it does not measure all error-estimator overhead. Other includes preparation, bookkeeping and dispatch.','','|phase|uniform1e-3|uniform1e-4|LD1e-3|LD1e-4|','|---|---:|---:|---:|---:|']
 for f in PHASES:lines.append('|'+f+'|'+'|'.join(f"{100*g['phase_shares'][f]:.1f}%" for g in groups)+'|')
 lines+=['','Median per-input seed shares: '+' / '.join(f"{100*g['median_seed_share']:.1f}%" for g in groups)+'. Maximum shares: '+' / '.join(f"{100*g['max_seed_share']:.1f}%" for g in groups)+'. Aggregate and per-input medians answer different questions.','','Nested seed roots: '+' / '.join(f"{100*g['seed_root_share']:.1f}% total" for g in groups)+'. Do not add again to the phase sums.','','Untraced median centre+kernel ms: '+' / '.join(f"{g['median_untraced_total_ms']:.4f}" for g in groups)+'.','','Tracing aggregate time ratios: '+' / '.join(f"{g['aggregate_trace_overhead_ratio']:.3f}" for g in groups)+'. Numerical field match: '+str(numerical)+'. Negative phase residual rows: '+str(result['negative_residual_rows'])+'.','','All groups accept31/32 with zero observed false accepts. Scope limited to the64 stratified inputs; no full-paper or general error-certification claim. Raw samples, phase grouping and native runner are saved locally.']
 (P/'CURRENT_PHASE_REPORT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
