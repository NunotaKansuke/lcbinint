"""Whole area resumes after a bounded partial pass without recomputation."""
import os,json,math,hashlib
from pathlib import Path
from .probe_build import activate

def main():
 for key in list(os.environ):
  if key.startswith('LCBININT_') and key!='LCBININT_PROBE_BUILD':os.environ.pop(key)
 os.environ['LCBININT_BOUNDARY_DIAGNOSTICS']='1';os.environ['LCBININT_DIAGNOSTIC_DISABLE_COMPONENT_REFINEMENT']='1';n=activate()._lcbinint;base=Path('tests/diagnostics/results/recal2026');source=json.loads((base/'adaptive-image-area-v6/summary.json').read_text());inputs=[source['rows'][i]['input'] for i in (0,7,14,35)];held=json.loads((base/'adaptive-image-area-holdout-v3/summary.json').read_text());inputs.append(dict(held['rows'][0],reference=held['rows'][0]['references'][-1]));rows=[]
 for r in inputs:
  t=n.binary_cartesian_trace(r['x'],r['y'],s=r['s'],q=1/r['q'],rho=r['rho'],source_bins=16)
  def create():return n._adaptive_image_area_from_trace(r['x'],r['y'],r['s'],1/r['q'],r['rho'],t['boundary_diagnostics'],t['centre_image_seeds'])
  state=create();flux=math.pi*r['rho']**2;initial=state.refine(flux*1,0)
  partial=state.refine(flux*1e-7,initial['total_new_nodes']+4);assert not partial['estimated_target_met'] and partial['splits']==2
  done=state.refine(flux*1e-7,40000);assert done['estimated_target_met']
  repeat=state.refine(flux*1e-7,40000);assert repeat['new_nodes']==0 and repeat['map_evaluations']==done['map_evaluations']
  fresh=create().refine(flux*1e-7,40000)
  assert fresh['area']==done['area'] and fresh['total_new_nodes']==done['total_new_nodes'] and fresh['map_evaluations']==done['map_evaluations']
  assert done['new_nodes']==2*(done['splits']-partial['splits'])
  rows.append(dict(input=r,initial=initial,partial=partial,done=done,fresh_exact=True,repeat_zero_new=True))
 out=base/'adaptive-image-area-resume-v2';out.mkdir(exist_ok=False);(out/'summary.json').write_text(json.dumps(dict(rows=rows,cases=len(rows),native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),scope='Budget-limited resume equivalence and zero re-evaluation; numerical independence supplied by separate VBM audit'),indent=2)+'\n');print('resume checks',len(rows),'exact area, node counts, map counts')
if __name__=='__main__':main()
