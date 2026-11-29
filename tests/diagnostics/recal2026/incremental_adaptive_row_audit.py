"""Persistent local adaptation; independent sextic slice quadrature."""
import os,json,math,hashlib
from pathlib import Path
from scipy.integrate import quad
from .probe_build import activate
from .row_geometry_cause_audit import interval_width

def main():
 for key in list(os.environ):
  if key.startswith('LCBININT_') and key!='LCBININT_PROBE_BUILD':os.environ.pop(key)
 os.environ['LCBININT_BOUNDARY_DIAGNOSTICS']='1';os.environ['LCBININT_DIAGNOSTIC_DISABLE_COMPONENT_REFINEMENT']='1'
 n=activate()._lcbinint;base=Path('tests/diagnostics/results/recal2026');source=json.loads((base/'cartesian-root-polish-20261013-v1/traces.json').read_text());rs=[t['input'] for t in source if t['input']['position']==0 and t['input']['c']==0 and t['input']['nbin']==16];rows=[];whole=[]
 for r in rs:
  t=n.binary_cartesian_trace(r['x'],r['y'],s=r['s'],q=1/r['q'],rho=r['rho'],source_bins=16);es=t['boundary_diagnostics'];flux=math.pi*r['rho']**2
  state=n._adaptive_rows_from_trace(r['x'],r['y'],r['s'],1/r['q'],r['rho'],es)
  first=state.refine(flux*1e-6,10000);second=state.refine(flux*1e-8,10000);repeat=state.refine(flux*1e-8,10000)
  assert repeat['new_nodes']==0 and repeat['map_evaluations']==second['map_evaluations']
  whole.append(dict(input=r,first=first,second=second,repeat=repeat))
  # Four separated regular intervals per geometry, including steep pieces.
  pairs=[]
  for a in es:
   candidates=[b for b in es if b['iy']==a['iy']+1 and a['lo']<=b['hi']+1 and b['lo']<=a['hi']+1]
   if len(candidates)!=1:continue
   b=candidates[0]
   if max(abs(a['lo']-b['lo']),abs(a['hi']-b['hi']))>1:continue
   pairs.append((a,b))
  for index in sorted(set(int((len(pairs)-1)*f) for f in (.1,.35,.65,.9))):
   a,b=pairs[index];h=a['cell_spacing'];state=n._adaptive_rows_from_trace(r['x'],r['y'],r['s'],1/r['q'],r['rho'],[a,b]);first=state.refine(flux*1e-7,2000);second=state.refine(flux*1e-10,2000)
   if second['leaves']==0:continue
   xlo=(min(a['lo'],b['lo'])-1)*h;xhi=(max(a['hi'],b['hi'])+1)*h
   def width(y):return interval_width(r,dict(cell_spacing=h,iy=y/h),xlo,xhi)[0]
   reference,err=quad(width,a['iy']*h,b['iy']*h,epsabs=flux*1e-12,epsrel=1e-10,limit=80)
   discrepancy=abs(second['regular_area']-reference)
   rows.append(dict(input=r,iy=a['iy'],first=first,second=second,reference=reference,reference_quad_indicator=err,absolute_area_error=discrepancy))
   assert second['target_met'] and discrepancy<=flux*2e-10+2*err,(r['key'],a['iy'],discrepancy,second)
 result=dict(rows=rows,whole=whole,independent_panels=len(rows),repeated_target_zero_new_evaluations=len(whole),native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),scope='regular intervals only; no whole-source acceptance or speed claim; derivative-Hermite local model; persistent two-quarter-point splitting')
 out=base/'incremental-adaptive-rows-v4';out.mkdir(exist_ok=False);(out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print('independent panels',len(rows),'whole regular states',len(whole),'unresolved',sum(v['second']['unresolved'] for v in whole))
if __name__=='__main__':main()
