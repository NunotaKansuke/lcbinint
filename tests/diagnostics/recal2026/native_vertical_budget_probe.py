"""Partial-cap budget exhaustion retains prior adopted flux and request isolation."""
import argparse,json,math,os
from pathlib import Path
from .probe_build import activate

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',default='native-local-vertical-v5');args=parser.parse_args()
    out=Path('tests/diagnostics/results/recal2026')/args.output
    rows=json.loads((out/'accuracy.json').read_text())
    for k in ['DIRECTIONAL_ADAPTIVE','LOCAL_ROW_INTERPOLATION','LOCAL_BOUNDARY_STRIPS','LOCAL_VERTICAL_CAPS','ADAPTIVE_COST_TRACE']:os.environ['LCBININT_DIAGNOSTIC_'+k]='1'
    n=activate()._lcbinint;checked=[]
    for c in [0,.5,1]:
        candidates=[r for r in rows if r['c']==c and r['tolerance']==1e-4 and r['cap_trials']>0]
        r=max(candidates,key=lambda r:r['cap_trials']);i=r['input']
        kw=dict(s=i['s'],q=1/i['q'],rho=i['rho'],limb_darkening=n.LimbDarkening(c,0),initial_bins=16,max_bins=512,absolute_tolerance=r['tolerance'])
        full=n.binary_adaptive_flux(i['x'],i['y'],**kw,max_lattice_maps=1000000)
        small=[]
        for stage in full['history'][:-1]:
            budget=int(stage[2])+1
            g=n.binary_adaptive_flux(i['x'],i['y'],**kw,max_lattice_maps=budget)
            assert not g['estimated_target_met'] and g['stop_reason']=='evaluation_budget'
            assert g['new_lattice_maps']<=budget and g['magnification']>0
            assert math.isclose(g['magnification'],g['history_magnification'][-1],rel_tol=5e-16)
            small.append(dict(budget=budget,magnification=g['magnification'],cap_trials=g['cap_trials'],cap_adopted=g['cap_adopted'],new_maps=g['new_lattice_maps'],stop_reason=g['stop_reason']))
        repeat=n.binary_adaptive_flux(i['x'],i['y'],**kw,max_lattice_maps=1000000)
        for key in ['magnification','error_indicator','new_lattice_maps','history','components','cap_trials','cap_adopted','reused_cap_rows']:
            assert repeat[key]==full[key]==r[key],key
        checked.append(dict(input=i,c=c,trials=small))
    assert any(g['cap_trials']>g['cap_adopted'] for r in checked for g in r['trials'])
    (out/'budget-regression.json').write_text(json.dumps(checked,indent=2));print('Partial cap budgets, last adopted flux, and full repeat: PASS')

if __name__=='__main__':main()
