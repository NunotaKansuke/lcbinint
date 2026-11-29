"""All horizontal intervals, including subcell intervals absent from run fill."""
import json,math
from pathlib import Path
from .row_geometry_cause_audit import interval_width

def main():
    base=Path('tests/diagnostics/results/recal2026');models=json.loads((base/'critical-height-residual-20261013-v2/summary.json').read_text())['rows'];results=[]
    for name in ('cartesian-residual-diagnostic-20261013-v2','cartesian-endpoint-holdout-20261013-v1'):
        for item in json.loads((base/name/'traces.json').read_text()):
            r=item['input'];model=next((v for v in models if v['input']['key']==r['key'] and v['corrected_error']>r['absolute_error']),None)
            if model is None:continue
            h=item['events'][0]['cell_spacing'];ys=[e['iy'] for e in item['events']];bound=abs(complex(r['x']+r['s']/(1+r['q']),r['y']))+r['s']+r['rho']+3
            area=0.;missing=[]
            for iy in range(min(ys)-1,max(ys)+2):
                es=[e for e in item['events'] if e['iy']==iy];width,intervals=interval_width(r,dict(iy=iy,cell_spacing=h),-bound,bound);area+=width*h
                if len(intervals)>len(es):missing.append(dict(iy=iy,actual_intervals=intervals,runs=[(e['lo'],e['hi']) for e in es]))
            original=sum(e['midpoint_area'] for e in item['events']);delta=(area-original)/(math.pi*r['rho']**2)
            error=abs(r['magnification']+delta+model['correction']-r['reference'])
            record=dict(input=r,horizontal_full_delta=delta,corrected_error=error,original_error=r['absolute_error'],missing=missing);results.append(record);print(r['key'],'delta',delta,'missing rows',len(missing),'error',error,'original',r['absolute_error'])
    out=base/'full-slice-cause-20261013-v1';out.mkdir(exist_ok=False);(out/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()
