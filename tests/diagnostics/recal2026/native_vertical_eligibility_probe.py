"""Untimed explanation of shared cap eligibility on the baseline adaptive path."""
import argparse,json,os
from pathlib import Path
from .probe_build import activate

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='native-local-vertical-v8');args=p.parse_args()
    out=Path('tests/diagnostics/results/recal2026')/args.output
    rows=json.loads((out/'accuracy.json').read_text());n=activate()._lcbinint
    for k in ['DIRECTIONAL_ADAPTIVE','LOCAL_ROW_INTERPOLATION','LOCAL_BOUNDARY_STRIPS','ADAPTIVE_COST_TRACE']:os.environ['LCBININT_DIAGNOSTIC_'+k]='1'
    for k in ['LOCAL_VERTICAL_CAPS','CAP_CLIP_PAD','ROW_PANEL_TRACE']:os.environ.pop('LCBININT_DIAGNOSTIC_'+k,None)
    counts=[]
    for c in [0,.5,1]:
        totals=dict(c=c,steps=0,y_only=0,short_component=0,horizontal_above_share=0,eligible_before_core_model=0)
        for r in rows:
            if r['source']!='main' or r['c']!=c or r['tolerance']!=1e-4:continue
            i=r['input'];g=n.binary_adaptive_flux(i['x'],i['y'],s=i['s'],q=1/i['q'],rho=i['rho'],limb_darkening=n.LimbDarkening(c,0),initial_bins=16,max_bins=512,absolute_tolerance=r['tolerance'],max_lattice_maps=1000000)
            costs={(int(a[0]),int(a[1])):a for a in g['cost_components']}
            for stage,gr in enumerate(g['refinement_grid_bins']):
                totals['steps']+=1
                if gr[3]!=gr[1] or gr[4]!=2*gr[2]:continue
                totals['y_only']+=1;a=costs[stage,int(gr[0])]
                score=abs(a[4]+a[5])+a[6]+a[7];target=r['tolerance']*score/max(g['history'][stage][1],score)
                if a[9]<25:totals['short_component']+=1
                elif abs(a[4])+a[6]>target/2:totals['horizontal_above_share']+=1
                else:totals['eligible_before_core_model']+=1
        counts.append(totals);print(totals)
    (out/'cap-eligibility-cause.json').write_text(json.dumps(counts,indent=2))

if __name__=='__main__':main()
