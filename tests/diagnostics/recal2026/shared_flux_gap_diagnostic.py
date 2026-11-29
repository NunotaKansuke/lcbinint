import os,json,math
from pathlib import Path
from .probe_build import activate

def main():
 os.environ['LCBININT_BOUNDARY_DIAGNOSTICS']='1';os.environ['LCBININT_ROW_RESIDUAL_DIAGNOSTICS']='1'
 n=activate()._lcbinint;b=Path('tests/diagnostics/results/recal2026');saved=json.loads((b/'shared-flux-underestimate-cause-v2/summary.json').read_text())['rows'];rows=[]
 for old in saved[:3]:
  r=old['input'];t=n.binary_cartesian_trace(r['x'],r['y'],s=r['s'],q=1/r['q'],rho=r['rho'],source_bins=128,limb_darkening_c=0);d=t['row_residual_candidate'];norm=math.pi*r['rho']**2
  row=dict(input=r,magnification=t['magnification'],candidate={k:(v/norm if k in ['signed_area_residual','endpoint','gap','rotated_patch','missing_image'] else v) for k,v in d.items()},events=t['boundary_diagnostics']);rows.append(row);print(r['s'],row['candidate'],flush=True)
 out=b/'shared-flux-gap-diagnostic-v1';out.mkdir(exist_ok=False);(out/'summary.json').write_text(json.dumps(dict(rows=rows),indent=2))
if __name__=='__main__':main()
