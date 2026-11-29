"""Matched opt-in local interior grouping pilot; saved independent references."""
import os,json,time,statistics,hashlib,argparse
from pathlib import Path
from .probe_build import activate

def main():
 parser=argparse.ArgumentParser();parser.add_argument("--output",default="local-interior-block-v1");parser.add_argument("--reference-source",default="adaptive-shared-flux-audit-v5");args=parser.parse_args()
 n=activate()._lcbinint
 root=Path('tests/diagnostics/results/recal2026')
 out=root/args.output
 source=json.loads((root/args.reference_source/'summary.json').read_text())['rows']
 rows=[]
 for r in source:
  i=r['input']; kw=dict(s=i['s'],q=1/i['q'],rho=i['rho'],limb_darkening=n.LimbDarkening(r['c'],0),initial_bins=16,max_bins=512,absolute_tolerance=r['tolerance'])
  pair={}
  for mode in ['baseline','blocks']:
   if mode=='blocks':os.environ['LCBININT_DIAGNOSTIC_INTERIOR_BLOCKS']='1'
   else:os.environ.pop('LCBININT_DIAGNOSTIC_INTERIOR_BLOCKS',None)
   got=n.binary_adaptive_flux(i['x'],i['y'],**kw)
   pair[mode]=dict(magnification=got['magnification'],actual_error=abs(got['magnification']-r['reference']),indicator=got['error_indicator'],met=got['estimated_target_met'],maps=got['new_lattice_maps'],refinements=got['component_refinements'])
  rows.append(dict(input=i,c=r['c'],tolerance=r['tolerance'],reference=r['reference'],**pair))
 (out/'accuracy.json').write_text(json.dumps(dict(rows=rows),indent=2))
 timings={}
 for tol in [1e-3,1e-4]:
  for c in [0,.5,1]:
   selected=[r for r in source if r['tolerance']==tol and r['c']==c]
   samples={m:[] for m in ['baseline','blocks']}
   for repeat in range(5):
    for mode in (['baseline','blocks'] if repeat%2==0 else ['blocks','baseline']):
     if mode=='blocks':os.environ['LCBININT_DIAGNOSTIC_INTERIOR_BLOCKS']='1'
     else:os.environ.pop('LCBININT_DIAGNOSTIC_INTERIOR_BLOCKS',None)
     start=time.perf_counter()
     for r in selected:
      i=r['input'];n.binary_adaptive_flux(i['x'],i['y'],s=i['s'],q=1/i['q'],rho=i['rho'],limb_darkening=n.LimbDarkening(c,0),initial_bins=16,max_bins=512,absolute_tolerance=tol)
     samples[mode].append(time.perf_counter()-start)
   medians={m:statistics.median(v) for m,v in samples.items()}
   timings[f'{tol}:{c}']=dict(count=len(selected),samples=samples,medians=medians,ratio=medians['blocks']/medians['baseline'])
   print(tol,c,timings[f'{tol}:{c}'],flush=True)
 summary=dict(rows=rows,timings=timings,native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),scope='Opt-in block grouping; no production routing change, independent saved VBM and radial LD references. Five alternating batches per target/profile.')
 (out/'summary.json').write_text(json.dumps(summary,indent=2))
 print('false accepts',sum(r['blocks']['met'] and r['blocks']['actual_error']>r['tolerance'] for r in rows),'not met',sum(not r['blocks']['met'] for r in rows),flush=True)
if __name__=='__main__':main()
