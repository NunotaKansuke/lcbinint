"""Check boundary polishing against independent horizontal slice roots."""
import json,math
from pathlib import Path
from .row_geometry_cause_audit import interval_width

def main():
    base=Path('tests/diagnostics/results/recal2026');old=json.loads((base/'row-geometry-cause-20261013-v1/summary.json').read_text())['rows'];traces=[]
    for name in ('cartesian-root-polish-20261013-v1','cartesian-root-polish-holdout-20261013-v1'):traces+=json.loads((base/name/'traces.json').read_text())
    cases=[]
    for record in old:
        r=record['input'];item=next(t for t in traces if t['input']['key']==r['key'])
        for defect in sorted(record['rows_with_geometry_defects'],key=lambda d:abs(d['area_defect']),reverse=True)[:30]:
            e=next(e for e in item['events'] if (e['iy'],e['lo'],e['hi'])==(defect['iy'],defect['lo'],defect['hi']))
            h=e['cell_spacing'];width,intervals=interval_width(r,e,(e['lo']-1.5)*h,(e['hi']+1.5)*h)
            # Historical windows cap at neighbouring runs; replicate them.
            neighbours=sorted([v for v in item['events'] if v['iy']==e['iy']],key=lambda e:e['lo']);j=neighbours.index(e);lo=(e['lo']-1.5)*h;hi=(e['hi']+1.5)*h
            if j:lo=max(lo,.5*(neighbours[j-1]['hi']+e['lo'])*h)
            if j+1<len(neighbours):hi=min(hi,.5*(e['hi']+neighbours[j+1]['lo'])*h)
            width,intervals=interval_width(r,e,lo,hi);new_defect=width*h-e['midpoint_area']
            assert abs(new_defect)<=abs(defect['area_defect'])+h*h*1e-10
            assert math.isfinite(e['left_fraction']) and math.isfinite(e['right_fraction'])
            cases.append(dict(key=r['key'],iy=e['iy'],lo=e['lo'],hi=e['hi'],old_area_defect=defect['area_defect'],new_area_defect=new_defect))
    out=base/'boundary-polish-regression-20261013-v1';out.mkdir(exist_ok=False);summary=dict(cases=len(cases),passed=len(cases),rows=cases,old_total_absolute_defect=sum(abs(r['old_area_defect']) for r in cases),new_total_absolute_defect=sum(abs(r['new_area_defect']) for r in cases),scope='Previously problematic 30 rows per each of 10 failing conditions; numeric sextic reference, not formal enclosure')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print({k:v for k,v in summary.items() if k!='rows'})
if __name__=='__main__':main()
