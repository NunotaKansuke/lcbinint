"""Untimed complete-row audit of retained cores, including the counterexample."""
import os,json,hashlib,argparse
from pathlib import Path
from .probe_build import activate
def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='boundary-strip-difference-v1');p.add_argument('--interpolated',action='store_true');args=p.parse_args()
    root=Path('tests/diagnostics/results/recal2026');out=root/args.output;out.mkdir(exist_ok=False)
    lc=activate();n=lc._lcbinint
    for key in ['INTERIOR_BLOCKS','LOCAL_ROW_INTERPOLATION','LOCAL_HORIZONTAL_ROWS','ADAPTIVE_JUMP4','ADAPTIVE_AXIS_RATIO']:
        os.environ.pop('LCBININT_DIAGNOSTIC_'+key,None)
    os.environ['LCBININT_DIAGNOSTIC_DIRECTIONAL_ADAPTIVE']='1'
    os.environ['LCBININT_DIAGNOSTIC_LOCAL_BOUNDARY_STRIPS']='1'
    os.environ['LCBININT_DIAGNOSTIC_AUDIT_BOUNDARY_STRIPS']='1'
    os.environ['LCBININT_DIAGNOSTIC_ADAPTIVE_COST_TRACE']='1'
    if args.interpolated:
        os.environ['LCBININT_DIAGNOSTIC_LOCAL_ROW_INTERPOLATION']='1'
        os.environ['LCBININT_DIAGNOSTIC_AUDIT_INTERPOLATED_ROWS']='1'
    rows=json.loads((root/'directional-adaptive-audit-v4/summary.json').read_text())['rows'];checked=[]
    for r in rows:
        i=r['input'];g=n.binary_adaptive_flux(i['x'],i['y'],s=i['s'],q=1/i['q'],rho=i['rho'],
            limb_darkening=n.LimbDarkening(r['c'],0),initial_bins=16,max_bins=512,absolute_tolerance=r['tolerance'])
        checked.append(dict(input=i,c=r['c'],tolerance=r['tolerance'],reference=r['reference'],
            actual_error=abs(g['magnification']-r['reference']),**g))
    (out/'summary.json').write_text(json.dumps(dict(rows=checked,
        native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),
        scope='Untimed diagnostic: every accepted retained core is explicitly evaluated on the fine row; this audit is disabled in speed measurements.'),indent=2))
    for c in [0,.5,1]:
        rs=[r for r in checked if r['c']==c]
        print(c,'rows',sum(r['strip_audit_rows'] for r in rs),'gap_rows',sum(r['strip_audit_gap_rows'] for r in rs),
            'maximum_single_row_difference',max(r['strip_audit_max_difference'] for r in rs),flush=True)
        print(c,'interpolated_rows',sum(r['interpolated_audit_rows'] for r in rs),'interpolated_gap_rows',sum(r['interpolated_audit_gap_rows'] for r in rs),
            'interpolated_max_difference',max(r['interpolated_audit_max_difference'] for r in rs),flush=True)
if __name__=='__main__':main()
