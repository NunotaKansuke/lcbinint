"""Join final adaptive timings to saved VBM timings and render existing six panels."""
import csv,json,math,hashlib,os
from collections import Counter
from pathlib import Path
OUT=Path(__file__).resolve().parents[3]/'tests/diagnostics/results/recal2026/final-adaptive-vbm-six-panel-20261013'
os.environ['MPLCONFIGDIR']=str(OUT/'matplotlib-cache')
import numpy as np
import paper_six_panel_style as style

_log_edges=style._log_edges
def edges(records,field,low,high,bins=12):
 return np.geomspace(low,high,bins+1) if field in ('q','rho') else _log_edges(records,field,low,high,bins=bins)
style._log_edges=edges
# The speed and accuracy panels have different valid populations when a scale
# estimate fails: retain the flux error while leaving the runtime ratio absent.
def cell_statistics(records,x_field,y_field,x_edges,y_edges,minimum_count):
 shape=(len(y_edges)-1,len(x_edges)-1)
 ratios=[[[] for _ in range(shape[1])] for _ in range(shape[0])]
 errors=[[[] for _ in range(shape[1])] for _ in range(shape[0])]
 for r in records:
  x=int(np.searchsorted(x_edges,r[x_field],side='right')-1);y=int(np.searchsorted(y_edges,r[y_field],side='right')-1)
  if r[x_field]==x_edges[-1]:x-=1
  if r[y_field]==y_edges[-1]:y-=1
  if not (0<=x<shape[1] and 0<=y<shape[0]):continue
  if math.isfinite(r['ratio']):ratios[y][x].append(r['ratio'])
  if math.isfinite(r['error']):errors[y][x].append(r['error'])
 counts=np.zeros(shape,dtype=int);speed=np.full(shape,np.nan);error=np.full(shape,np.nan)
 for y in range(shape[0]):
  for x in range(shape[1]):
   counts[y,x]=len(ratios[y][x])
   if counts[y,x]>=minimum_count:speed[y,x]=float(np.median(ratios[y][x]))
   if len(errors[y][x])>=minimum_count:error[y,x]=float(np.percentile(errors[y][x],95))
 return counts,speed,error
style._cell_statistics=cell_statistics

def main():
 inputs=json.loads((OUT/'matched-inputs.json').read_text());raw=list(csv.DictReader((OUT/'raw.tsv').open(),delimiter='\t'))
 assert len(inputs)==len(raw)==14432
 scale_rows=list(csv.DictReader((OUT/'scale-cost.tsv').open(),delimiter='\t')) if (OUT/'scale-cost.tsv').exists() else []
 assert len(scale_rows)==7216, 'relative-target scale cost is required before final speed plots'
 scale_by_geometry={}
 geometry_ids={}
 for i in inputs:
  geom=(i['case_id'],i['profile'],i['d_bin_index'],i['epoch_index'])
  if geom not in geometry_ids:geometry_ids[geom]=len(geometry_ids)
 assert len(geometry_ids)==len(scale_rows)
 for row in scale_rows:
  key=int(row['scale_key']);assert key not in scale_by_geometry
  scale_by_geometry[key]=row
 by={int(r['key']):r for r in raw};assert len(by)==len(inputs) and set(by)=={r['key'] for r in inputs}
 joined=[]
 for i in inputs:
  r=by[i['key']];assert float(r['target'])==i['target']
  geometry=(i['case_id'],i['profile'],i['d_bin_index'],i['epoch_index']);sr=scale_by_geometry[geometry_ids[geometry]]
  scale_ms=float(sr['median_scale_ms']);scale_mu=float(sr['mu_scale']);reported_scale=float(r['scale_magnification'])
  mu=float(r['magnification']);adaptive_ms=float(r['ms']);ms=adaptive_ms+scale_ms
  scale_valid=math.isfinite(scale_ms) and scale_ms>0 and math.isfinite(scale_mu)
  if scale_valid and math.isfinite(reported_scale):
   assert abs(scale_mu-reported_scale)<=1e-12*max(1.0,abs(reported_scale))
  value_finite=math.isfinite(mu) and mu>0 and math.isfinite(i['reference']) and i['reference']>0
  timing_finite=scale_valid and math.isfinite(adaptive_ms) and adaptive_ms>0 and math.isfinite(ms)
  err=abs(mu-i['reference'])/abs(i['reference']) if value_finite else math.nan
  accepted=bool(int(r['met']))
  actual_pass=value_finite and err<=i['target']
  joined.append(dict(**i,magnification=mu,ms=ms if timing_finite else math.nan,adaptive_ms=adaptive_ms,scale_ms=scale_ms,error=err,ratio=i['vbm_ms']/ms if value_finite and timing_finite else math.nan,ratio_adaptive_only=i['vbm_ms']/adaptive_ms if value_finite and math.isfinite(adaptive_ms) and adaptive_ms>0 else math.nan,a_finite=i['reference'],value_finite=value_finite,scale_valid=scale_valid,timing_finite=timing_finite,accepted=accepted,actual_pass=actual_pass,stop_reason=r['stop_reason'],error_indicator=float(r['error_indicator']),absolute_tolerance=float(r['abs_tolerance']),maps=int(r['maps']),refinements=int(r['refinements'])))
 with (OUT/'joined.tsv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(joined[0]),delimiter='\t');w.writeheader();w.writerows(joined)
 groups=[]
 for profile in ('uniform','linear'):
  for target in (1e-3,1e-4):
   rs=[r for r in joined if r['profile']==profile and r['target']==target];value_rows=[r for r in rs if r['value_finite']];timed=[r for r in value_rows if r['timing_finite']];eligible=[r for r in timed if r['accepted'] and r['actual_pass']]
   ratios=np.asarray([r['ratio'] for r in timed]);errors=np.asarray([r['error'] for r in value_rows]);eligible_ratios=np.asarray([r['ratio'] for r in eligible])
   q=edges(rs,'q',1e-4,1);rho=edges(rs,'rho',3e-5,1);counts,_,_=style._cell_statistics(value_rows,'q','rho',q,rho,8)
   all_counts=np.zeros((len(rho)-1,len(q)-1),dtype=int)
   for r in rs:
    x=min(len(q)-2,int(np.searchsorted(q,r['q'],side='right')-1));y=min(len(rho)-2,int(np.searchsorted(rho,r['rho'],side='right')-1))
    if 0<=x<len(q)-1 and 0<=y<len(rho)-1:all_counts[y,x]+=1
   adaptive_only_ratios=np.asarray([r['ratio_adaptive_only'] for r in value_rows if math.isfinite(r['ratio_adaptive_only'])])
   g=dict(profile=profile,target=target,count=len(rs),value_finite=len(value_rows),timed=len(timed),scale_failed=sum(not r['scale_valid'] for r in rs),timing_missing=sum(not r['timing_finite'] for r in rs),estimated_met=sum(r['accepted'] for r in rs),actual_pass=sum(r['actual_pass'] for r in rs),false_accept=sum(r['accepted'] and not r['actual_pass'] for r in rs),stop_reasons=dict(Counter(r['stop_reason'] for r in rs)),median_ratio_all=float(np.median(ratios)) if len(ratios) else None,median_ratio_adaptive_only=float(np.median(adaptive_only_ratios)) if len(adaptive_only_ratios) else None,win_rate_adaptive_only=float(np.mean(adaptive_only_ratios>1)) if len(adaptive_only_ratios) else None,win_rate_all=float(np.mean(ratios>1)) if len(ratios) else None,median_ratio_accepted_and_accurate=float(np.median(eligible_ratios)) if eligible else None,win_rate_accepted_and_accurate=float(np.mean(eligible_ratios>1)) if eligible else None,accepted_and_accurate=len(eligible),p95_relative_error=float(np.percentile(errors,95)) if len(errors) else None,max_relative_error=float(np.max(errors)) if len(errors) else None,median_ms=float(np.median([r['ms'] for r in timed])) if timed else None,median_scale_ms=float(np.median([r['scale_ms'] for r in timed])) if timed else None,median_adaptive_ms=float(np.median([r['adaptive_ms'] for r in timed])) if timed else None,median_scale_fraction=float(np.median([r['scale_ms']/r['ms'] for r in timed])) if timed else None,q_rho_populated=int(np.sum(counts>=8)),q_rho_min_count=int(np.min(counts)),q_rho_counts=counts.tolist())
   groups.append(g)
   g['q_rho_input_populated']=int(np.sum(all_counts>=8));g['q_rho_input_min_count']=int(np.min(all_counts))
   if profile=='uniform':
    boundaries=(.01,.1,1,2,3,4,6,8,16)
   else:boundaries=(.03,.1,1,2,4,6,8,12,16)
   style.SPEED_BOUNDARIES=np.asarray(boundaries)
   style.SPEED_LABELS=tuple([f'$<{boundaries[0]:g}\\times$']+[f'${x:g}\\times$' for x in boundaries[:-1]]+[f'$\\geq{boundaries[-1]:g}\\times$'])
   e=(1e-5,2e-5,5e-5,1e-4,2e-4,5e-4,1e-3) if target==1e-4 else (1e-4,2e-4,5e-4,1e-3,2e-3,5e-3,1e-2)
   style.ERROR_BOUNDARIES=np.asarray(e)
   style.ERROR_LABELS=tuple([f'$\\leq{e[0]:g}$']+[f'${x:g}$' for x in e[1:]]+[f'$\\geq{e[-1]:g}$'])
   target_tag=f'{target:.0e}'.replace('-0','-')
   style.make_figure(value_rows,['saved VBM timing/reference TSV, current frozen adaptive kernel'],OUT/'figures'/f'{profile}_{target_tag}',profile,target,8)
   print(json.dumps(g),flush=True)
 summary=dict(groups=groups,count=len(joined),certified=False,complete_error_model=False,hatching='No cell hatching; stop and acceptance failures are counted in the table and retained row-by-row in joined.tsv.',timing_comparison='All-in current time includes a separately measured nbin16 relative-to-absolute scale call plus a fresh adaptive call. The adaptive-only ratio excludes that duplicate scale call and is diagnostic, not end-to-end production timing. Normal seeds and nbin selection are included; caustic construction and Python overhead are excluded; VBM timings are saved warmed direct-kernel values.')
 (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 lines=['# Frozen adaptive vs saved VBM: six-panel benchmark','','Kernel commit: `a68bca9`; original seed path, initial `nbin=16`, per-axis maximum512, map budget1,000,000. Three warmups and five native timed calls. Each adaptive call starts with empty state. Caustic cache is constructed before timed calls.','', 'Relative targets1e-3/1e-4 are converted with a corrected nbin16 initial flux from this kernel. The runner measured this scale in a separate call, then started a fresh adaptive request with an empty map/lattice state. It did not transfer the initial map or reuse its work. Thus the reported total adds a duplicate nbin16 pass to every adaptive timing. Neither VBM times nor references enter runtime selection. The native adapter matches the frozen Python entry on eight pilot cases.','', 'VBM timings and1e-6 references are restored from the saved local joined table; the old temporary raw files no longer exist. These VBM timings are historical rather than contemporaneously retimed. Current timing includes the separate scale call, normal seeds and adaptive selection; the legacy native timing excluded a duplicate point solve. Model construction, caustic construction, Python and I/O are outside current timing.','', 'Here `R=t_VBM/t_current`; `R>1` means the current kernel is faster. `R_adaptive-only` uses the same adaptive rows and relative-to-absolute tolerances but excludes the separately measured scale call; it isolates the current adaptive request and is not a production end-to-end result. Four figures retain the existing six-panel layout: columns q-rho, A-rho, A-q; upper row median R, lower row p95 relative difference from1e-6 references. Protocol q/rho edges remain12x12, minimum population8. No failure hatching is used: cells with fewer than eight finite rows are blank, and stop/acceptance failures are counted in this report and retained row-by-row in `joined.tsv`.','', '| profile | target | median scale ms | median adaptive ms | median total ms | scale share | flux values / total | timed / total | scale failures | timing unavailable | estimated met | actual pass / flux values | false accept | median R all-in | median R adaptive-only | median R accepted and accurate | p95 relative error |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
 for g in groups:lines.append(f"|{g['profile']}|{g['target']:g}|{g['median_scale_ms']:.4f}|{g['median_adaptive_ms']:.4f}|{g['median_ms']:.4f}|{g['median_scale_fraction']:.1%}|{g['value_finite']}/{g['count']}|{g['timed']}/{g['count']}|{g['scale_failed']}|{g['timing_missing']}|{g['estimated_met']}|{g['actual_pass']}/{g['value_finite']}|{g['false_accept']}|{g['median_ratio_all']:.4g}|{g['median_ratio_adaptive_only']:.4g}|{g['median_ratio_accepted_and_accurate'] if g['median_ratio_accepted_and_accurate'] is not None else float('nan'):.4g}|{g['p95_relative_error']:.4g}|")
 lines+=['','The historical base160 configuration draw and the q-rho coverage extension are different populations. These tables describe the full coverage corpus; they do not establish an iid speed law. Raw failures are retained; no gate is loosened. General mathematical certification remains incomplete.','','Reproduction: run `final_adaptive_paper_campaign.py` and `final_adaptive_scale_cost_campaign.py` (each resumes complete shards), then `final_adaptive_paper_report.py`. Inputs, saved comparison-side data, provenance, native adapters and logs are retained in this directory.']
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':main()
