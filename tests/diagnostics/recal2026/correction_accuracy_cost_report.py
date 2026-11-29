"""Paired error/cost frontiers; truth-selected grids are retrospective bounds."""
import csv,json,math,statistics,hashlib
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'tests/diagnostics/results/recal2026/correction-accuracy-cost-20261013'
FIXED=['pre-bennett','bennett','corrected']
LADDER=[8,12,16,24,32,48,64,96,128,192,256]
def median(xs):return float(statistics.median(xs)) if xs else None
def main():
 state=json.loads((OUT/'status.json').read_text())
 if state['state']!='measurement_complete':raise RuntimeError('Campaign incomplete')
 inputs=json.loads((OUT/'inputs.json').read_text());raw=[];statuses=[];vbms={}
 for i in inputs:
  k=i['sample_id']
  for name,mode in [(x,'fixed') for x in FIXED]+[('corrected','adaptive')]:
   path=OUT/'jobs'/f'{k:03d}-{name}-{mode}.tsv'
   if path.exists():
    for r in csv.DictReader(path.open(),delimiter='\t'):
     for f in ['target','magnification','ms','indicator','scale_ms']:r[f]=float(r[f])
     for f in ['sample_id','nbin','converged','refinement_level','maps','refinements']:r[f]=int(r[f])
     r.update(version=name,mode=mode,profile=i['profile'],reference=i['reference'],error=abs(r['magnification']-i['reference'])/abs(i['reference']))
     raw.append(r)
   status=OUT/'jobs'/f'{k:03d}-{name}-{mode}.status.json'
   if status.exists():statuses.append(json.loads(status.read_text()))
  p=OUT/'jobs'/f'{k:03d}-vbm.json'
  if p.exists():vbms[k]=json.loads(p.read_text())
 fixed=defaultdict(list);adapt={}
 for r in raw:
  if r['mode']=='fixed':fixed[(r['sample_id'],r['version'],r['method'])].append(r)
  elif r['target']>0:adapt[(r['sample_id'],r['target'])]=r
 def valid(r):return r['converged'] and math.isfinite(r['magnification']) and math.isfinite(r['ms']) and r['ms']>0
 selections=[]
 for i in inputs:
  for version in FIXED:
   for tol in [1e-3,1e-4]:
    for selector in ['single_pass','three_pass','tail_pass']:
     candidates=[]
     for method in ['cartesian','polar']:
      rs=sorted(fixed[(i['sample_id'],version,method)],key=lambda r:r['nbin'])
      for index,r in enumerate(rs):
       if not(valid(r) and r['error']<=tol):continue
       if selector=='three_pass':
        tail=rs[index:index+3]
        if len(tail)!=3 or any(not valid(t) or t['error']>tol for t in tail):continue
       if selector=='tail_pass':
        tail=rs[index:]
        if len(tail)<3 or any(not valid(t) or t['error']>tol for t in tail):continue
       candidates.append(r)
     best=min(candidates,key=lambda r:r['ms']) if candidates else None
     selections.append(dict(sample_id=i['sample_id'],profile=i['profile'],version=version,target=tol,selector=selector,resolved=best is not None,method=best['method'] if best else None,nbin=best['nbin'] if best else None,ms=best['ms'] if best else None,error=best['error'] if best else None))
 by={(s['sample_id'],s['version'],s['target'],s['selector']):s for s in selections}
 groups=[];pairs=[]
 for profile in ['uniform','linear']:
  cohort=[i for i in inputs if i['profile']==profile]
  for tol in [1e-3,1e-4]:
   for selector in ['single_pass','three_pass','tail_pass']:
    for version in FIXED:
     chosen=[by[(i['sample_id'],version,tol,selector)] for i in cohort];ok=[s for s in chosen if s['resolved']]
     ratios=[next(t['ms'] for t in vbms[s['sample_id']]['timings'] if t['target']==tol)/s['ms'] for s in ok if s['sample_id'] in vbms]
     groups.append(dict(profile=profile,target=tol,version=version,selector=selector,count=len(cohort),resolved=len(ok),median_ms=median([s['ms'] for s in ok]),median_nbin=median([s['nbin'] for s in ok]),polar_count=sum(s['method']=='polar' for s in ok),median_vbm_over_kernel=median(ratios),vbm_win_fraction=sum(r>1 for r in ratios)/len(ratios) if ratios else None))
    for numerator,denominator in [('bennett','pre-bennett'),('corrected','bennett')]:
     ss=[(by[(i['sample_id'],numerator,tol,selector)],by[(i['sample_id'],denominator,tol,selector)]) for i in cohort];ss=[(a,b) for a,b in ss if a['resolved'] and b['resolved']]
     ratios=[a['ms']/b['ms'] for a,b in ss]
     pairs.append(dict(profile=profile,target=tol,selector=selector,comparison=numerator+'/'+denominator,count=len(ss),median_ratio=median(ratios),numerator_faster=sum(r<1 for r in ratios),sum_time_ratio=sum(a['ms'] for a,b in ss)/sum(b['ms'] for a,b in ss) if ss else None))
    for scale in [False,True]:
     validpairs=[]
     for i in cohort:
      a=adapt.get((i['sample_id'],tol));b=by[(i['sample_id'],'corrected',tol,selector)]
      if a and valid(a) and a['error']<=tol and b['resolved']:validpairs.append((a,b))
     ratios=[(a['ms']+(a['scale_ms'] if scale else 0))/b['ms'] for a,b in validpairs]
     pairs.append(dict(profile=profile,target=tol,selector=selector,comparison=('adaptive_with_scale' if scale else 'adaptive_request')+'/corrected',count=len(ratios),median_ratio=median(ratios),numerator_faster=sum(r<1 for r in ratios),sum_time_ratio=sum(a['ms']+(a['scale_ms'] if scale else 0) for a,b in validpairs)/sum(b['ms'] for a,b in validpairs) if validpairs else None))
   aa=[adapt.get((i['sample_id'],tol)) for i in cohort];finite=[a for a in aa if a and math.isfinite(a['ms']) and math.isfinite(a['error'])];passing=[a for a in finite if a['error']<=tol];accepted=[a for a in finite if a['converged']];acceptedpassing=[a for a in accepted if a['error']<=tol]
   groups.append(dict(profile=profile,target=tol,version='adaptive',count=len(cohort),finite=len(finite),actual_pass=len(passing),accepted=len(accepted),accepted_and_accurate=len(acceptedpassing),false_accept=sum(a['error']>tol for a in accepted),p95_error=float(np.percentile([a['error'] for a in finite],95)) if finite else None,median_ms=median([a['ms'] for a in finite]),median_scale_ms=median([a['scale_ms'] for a in finite]),median_refinements=median([a['refinements'] for a in finite]),median_vbm_over_kernel=median([next(t['ms'] for t in vbms[a['sample_id']]['timings'] if t['target']==tol)/a['ms'] for a in finite if a['sample_id'] in vbms])))
 # Explicitly report where the resolution ladder is truncated by the cost cap.
 coverage=[]
 for (key,version,method),rs in fixed.items():
  coverage.append(dict(sample_id=key,version=version,method=method,rows=len(rs),last_nbin=max(r['nbin'] for r in rs),last_ms=rs[-1]['ms']))
 sensitivity=[]
 for s in selections:
  if s['resolved'] and s['sample_id'] in vbms:
   rs=fixed[(s['sample_id'],s['version'],s['method'])];r=next(x for x in rs if x['nbin']==s['nbin']);ref=vbms[s['sample_id']]['reference_1e7'];err=abs(r['magnification']-ref)/abs(ref)
   if err>s['target']:sensitivity.append(dict(sample_id=s['sample_id'],version=s['version'],target=s['target'],selector=s['selector'],error_saved=s['error'],error_refined=err))
 result=dict(sample_count=len(inputs),geometry_count=len(inputs)//2,measured_rows=len(raw),status_counts=dict(Counter(r['state'] for r in statuses)),groups=groups,pairs=pairs,coverage=coverage,vbm_reference_count=len(vbms),max_reference_gap=max((v['reference_gap'] for v in vbms.values()),default=None),selection_reference_sensitivity=sensitivity,certified=False,selection_warning='Grid and route selected using independent reference after measurement. Single-pass optimum can include accidental cancellation. Three-pass additionally requires this and next two measured grid values to pass. Neither is a runtime acceptance policy.',adaptive_timing='Request-only uses own initial16 scale provided outside its timer; separate measured scale cost is also reported as scale+request and duplicates the initial lattice. This is a diagnostic of the frozen prototype, not an implemented single-request relative-tolerance API.')
 (OUT/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
 with (OUT/'selections.tsv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(selections[0]),delimiter='\t');w.writeheader();w.writerows(selections)
 with (OUT/'joined-curves.tsv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(raw[0]),delimiter='\t');w.writeheader();w.writerows(raw)
 def fmt(v):return 'unresolved' if v is None else f'{v:.3g}'
 lines=['# Correction accuracy / kernel cost comparison','',f'{len(inputs)//2} stratified geometries, both uniform and linear LD c=.5 ({len(inputs)} profile inputs). Same source coordinates and timing boundary; center image positions and caustic construction outside native kernel timers. One pinned CPU, one worker, 2 GiB address-space limit per worker, one warmup and three repetitions per fixed grid. Fixed Cartesian and polar tested separately.','', 'Pre-Bennett is commit6be6faf; Bennett is its direct child232cc4a; these archive builds differ by the Bennett integration commit. Corrected fixed and adaptive use frozen overlay a68bca9. The two archived versions are an isolated commit comparison, not a reconstruction of the September9 binary with undocumented working-tree changes.','',f'Grid ladder: {LADDER}. A route is truncated after a measured kernel call exceeds500ms; process timeout120s. Exceptions, partial rows and unresolved targets are retained. Status counts: {result["status_counts"]}.','', 'Saved VBM RelTol1e-6 values remain the primary reference. Direct VBM timings are retaken at1e-3 and1e-4 on this same host/CPU. Additional RelTol1e-7 values audit the reference floor.','',f'Completed reference audits: {len(vbms)}/{len(inputs)}; maximum relative reference gap: {fmt(result["max_reference_gap"])}. Chosen grids changing pass classification with the refined reference: {len(sensitivity)}.','', '## Paired precision-matched cost ratios','', 'A ratio below1 favors the numerator. Primary selector requires three consecutive tested resolutions to meet the actual reference error; its recorded cost is one call at the first resolution. Choice uses truth after measurement and is a retrospective lower bound, not an operational selector. Common successful inputs only; coverage is shown below.','', '| profile | relative target | comparison | paired inputs | median time ratio | numerator faster |','|---|---:|---|---:|---:|---:|']
 for r in pairs:
  if r['selector']=='three_pass':lines.append(f'|{r["profile"]}|{r["target"]:g}|{r["comparison"]}|{r["count"]}|{fmt(r["median_ratio"])}|{r["numerator_faster"]}|')
 lines+=['','## Fixed-grid coverage and chosen resolutions','','| profile | target | version | resolved / total | median nbin | polar selected | median VBM/kernel |','|---|---:|---|---:|---:|---:|---:|']
 for r in groups:
  if r.get('selector')=='three_pass':lines.append(f'|{r["profile"]}|{r["target"]:g}|{r["version"]}|{r["resolved"]}/{r["count"]}|{fmt(r["median_nbin"])}|{r["polar_count"]}|{fmt(r["median_vbm_over_kernel"])}|')
 lines+=['','## Adaptive outcomes','','| profile | target | finite / total | accepted and accurate | accepted but over target | p95 relative error | median request ms | median scale ms | median VBM/request |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for r in groups:
  if r['version']=='adaptive':lines.append(f'|{r["profile"]}|{r["target"]:g}|{r["finite"]}/{r["count"]}|{r["accepted_and_accurate"]}|{r["false_accept"]}|{fmt(r["p95_error"])}|{fmt(r["median_ms"])}|{fmt(r["median_scale_ms"])}|{fmt(r["median_vbm_over_kernel"])}|')
 lines+=['','The request-only adaptive timing excludes a separately measured initial16 scale pass. Adding that scale duplicates the initial lattice; both versions are retained. General error certification is incomplete.','','Full single-pass, three-pass and sustained-tail selections, cost-cap coverage, reference sensitivity and status rows are retained in summary.json, selections.tsv, joined-curves.tsv and jobs/. Figures use the actual measured error and kernel time for the first four selected geometries, rather than an aggregate ratio of mismatched medians.']
 (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
 print('rows',len(raw),'groups',len(groups),'pairs',len(pairs))
 print('\n'.join(lines[lines.index('## Paired precision-matched cost ratios'):lines.index('## Fixed-grid coverage and chosen resolutions')]))
if __name__=='__main__':main()
