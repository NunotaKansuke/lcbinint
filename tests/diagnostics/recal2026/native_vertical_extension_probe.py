"""Force physical-cap clip extension and check reuse preserves the result."""
import argparse,json,math,os
from pathlib import Path
from .probe_build import activate

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='native-local-vertical-v8');args=p.parse_args()
    out=Path('tests/diagnostics/results/recal2026')/args.output
    rows=json.loads((out/'accuracy.json').read_text());n=activate()._lcbinint
    for k in ['DIRECTIONAL_ADAPTIVE','LOCAL_ROW_INTERPOLATION','LOCAL_BOUNDARY_STRIPS','LOCAL_VERTICAL_CAPS']:os.environ['LCBININT_DIAGNOSTIC_'+k]='1'
    checked=[]
    for c in [0,.5,1]:
        r=max([r for r in rows if r['c']==c and r['tolerance']==1e-4 and r['cap_trials']>0],key=lambda r:r['cap_trials']);i=r['input']
        kw=dict(s=i['s'],q=1/i['q'],rho=i['rho'],limb_darkening=n.LimbDarkening(c,0),initial_bins=16,max_bins=512,absolute_tolerance=r['tolerance'],max_lattice_maps=1000000)
        os.environ.pop('LCBININT_DIAGNOSTIC_CAP_CLIP_PAD',None)
        base=n.binary_adaptive_flux(i['x'],i['y'],**kw)
        for key in ['magnification','error_indicator','components','history']:assert base[key]==r[key],key
        os.environ['LCBININT_DIAGNOSTIC_CAP_CLIP_PAD']='0'
        extended=n.binary_adaptive_flux(i['x'],i['y'],**kw)
        assert extended['cap_extensions']>0 and extended['reused_cap_rows']>0
        assert extended['estimated_target_met'] and abs(extended['magnification']-r['reference'])<=r['tolerance']
        for key in ['magnification','error_indicator']:assert math.isclose(extended[key],base[key],rel_tol=2e-13,abs_tol=2e-13),(c,key,extended[key],base[key])
        checked.append(dict(c=c,input=i,extensions=extended['cap_extensions'],reused_cap_rows=extended['reused_cap_rows'],magnitude_difference=extended['magnification']-base['magnification'],error_difference=extended['error_indicator']-base['error_indicator']))
    os.environ['LCBININT_DIAGNOSTIC_CAP_CLIP_PAD']='2'
    try:n.binary_adaptive_flux(i['x'],i['y'],**kw)
    except ValueError:pass
    else:raise AssertionError('invalid diagnostic clip pad accepted')
    os.environ.pop('LCBININT_DIAGNOSTIC_CAP_CLIP_PAD',None)
    repeat=n.binary_adaptive_flux(i['x'],i['y'],**kw)
    assert repeat['magnification']==base['magnification']
    (out/'extension-regression.json').write_text(json.dumps(checked,indent=2));print('Forced extension for uniform/c=.5/c=1, reuse and no request-state leak: PASS')

if __name__=='__main__':main()
