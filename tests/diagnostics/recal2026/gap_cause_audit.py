import json
from pathlib import Path
from .lens_endpoint_model_audit import chains,evaluate

def main():
    base=Path('tests/diagnostics/results/recal2026');results=[]
    for name in ('cartesian-residual-diagnostic-20261013-v2','cartesian-endpoint-holdout-20261013-v1'):
        for item in json.loads((base/name/'traces.json').read_text()):
            r=item['input']
            if r['c']!=0 or r['s']!=1:continue
            rows={}
            for e in item['events']:rows.setdefault(e['iy'],[]).append(e)
            gaps=[]
            for iy,es in rows.items():
                es=sorted(es,key=lambda e:e['lo'])
                for l,u in zip(es,es[1:]):
                    h=l['cell_spacing'];width=(u['lo']-u['left_fraction']-l['hi']-l['right_fraction'])*h
                    if width>0:gaps.append(dict(iy=iy,lo=l['hi'],hi=u['lo'],midpoint_area=h*width,cell_spacing=h,outer_weight=1.))
            for direction,es in chains(gaps):
                f=es[0]
                if not any(p['lo']<=f['lo'] and p['hi']>=f['hi'] for p in rows.get(f['iy']-direction,[])):continue
                row=dict(key=r['key'],direction=direction,row=f['iy'],widths=[e['midpoint_area']/e['cell_spacing'] for e in es])
                try:row.update(status='resolved',reference=evaluate(r,direction,es))
                except Exception as exc:row.update(status='unresolved',reason=str(exc))
                results.append(row);print(row)
    out=base/'gap-cause-20261013-v1';out.mkdir(exist_ok=False);(out/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()
