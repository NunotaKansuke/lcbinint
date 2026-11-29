"""Bounded retained-component adaptive checks against saved independent references."""
import argparse,json,hashlib,time
from pathlib import Path
from .probe_build import activate

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',default='adaptive-shared-flux-audit-v1');p.add_argument('--limit',type=int,default=0);p.add_argument('--reference-source',action='append');a=p.parse_args()
 lc=activate();n=lc._lcbinint;b=Path('tests/diagnostics/results/recal2026');unique={}
 for source in (a.reference_source or ['paired-ld-centred-replay-v1','paired-ld-centred-fresh-v1','paired-ld-centred-new-fresh-v1']):
  for r in json.load(open(b/source/'summary.json'))['rows']:
   if r['c'] not in [0,.5,1]:continue
   i=r['input'];key=tuple(i[k] for k in ['s','q','x','y','rho'])+(r['c'],);unique.setdefault(key,(source,r))
 rows=[];out=b/a.output;out.mkdir(exist_ok=False)
 profiles=list(unique.values());profiles=profiles[:a.limit] if a.limit else profiles
 for source,r in profiles:
  i=r['input'];c=r['c'];kw=dict(s=i['s'],q=1/i['q'],rho=i['rho'],limb_darkening=n.LimbDarkening(c,0))
  for tol in [1e-3,1e-4]:
   start=time.perf_counter();got=n.binary_adaptive_flux(i['x'],i['y'],**kw,initial_bins=16,max_bins=512,absolute_tolerance=tol)
   row=dict(input=i,c=c,tolerance=tol,reference=r['reference'],actual_error=abs(got['magnification']-r['reference']),elapsed=time.perf_counter()-start,reference_source=source,**got);rows.append(row)
   print(i['s'],c,tol,row['actual_error'],got['error_indicator'],got['stop_reason'],got['largest_bins'],got['new_lattice_maps'],got['reused_lattice_maps'],flush=True)
   (out/'progress.json').write_text(json.dumps(dict(rows=rows),indent=2)+'\n')
 (out/'summary.json').write_text(json.dumps(dict(rows=rows,native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),scope='Saved independent VBM/radial LD references. Initial16, max512, absolute tolerances1e-3/1e-4; no global flux-difference stopping rule.'),indent=2)+'\n')
 for t in [1e-3,1e-4]:
  rs=[r for r in rows if r['tolerance']==t];print('SUMMARY',t,len(rs),'met',sum(r['estimated_target_met'] for r in rs),'actual_pass',sum(r['actual_error']<=t for r in rs),'false_accept',sum(r['estimated_target_met'] and r['actual_error']>t for r in rs),flush=True)
if __name__=='__main__':main()
