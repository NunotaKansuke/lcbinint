import os,json,math
from pathlib import Path
from .probe_build import activate
from .critical_height_residual_audit import graph
from .rotated_boundary_patch_audit import patch

def main():
    os.environ['LCBININT_BOUNDARY_DIAGNOSTICS']='1';os.environ['LCBININT_DIAGNOSTIC_DISABLE_COMPONENT_REFINEMENT']='1';n=activate()._lcbinint
    base=Path('tests/diagnostics/results/recal2026');source=json.loads((base/'global-residual-fresh-holdout-20261013-v1/summary.json').read_text());results=[]
    for r in source['rows']:
        if r['corrected_error']<r['baseline_error']:continue
        t=n.binary_cartesian_trace(r['x'],r['y'],s=r['s'],q=1/r['q'],rho=r['rho'],source_bins=r['nbin']);es=t['boundary_diagnostics'];rows,b,a=graph(es);pairs=[]
        for i,e in enumerate(es):
            if len(a[i])!=1:continue
            j=a[i][0]
            if len(b[j])!=1:continue
            regular=True
            for node in (i,j):
                for links in (a,b):
                    current=node
                    for step in range(2):
                        if len(a[current])!=1 or len(b[current])!=1:regular=False;break
                        current=links[current][0]
            if not regular:continue
            f=es[j];move=max(abs(e['lo']-f['lo']),abs(e['hi']-f['hi']));width=min(e['hi']-e['lo']+1,f['hi']-f['lo']+1);pairs.append((move/width,i,j))
        for score,i,j in sorted(pairs,reverse=True)[:8]:
            try:
                result=patch(r,es[i],es[j],16);value=r['baseline']+(r['candidate']['signed_area_residual']+result['local_residual']+result['tail'])/(math.pi*r['rho']**2)
                record=dict(s=r['s'],q=r['q'],index=r['index'],rows=[es[i]['iy'],es[j]['iy']],score=score,patch=result,old_error=r['corrected_error'],new_error=abs(value-r['references'][-1]))
            except (ValueError,RuntimeError,ZeroDivisionError) as exc:record=dict(s=r['s'],index=r['index'],rows=[es[i]['iy'],es[j]['iy']],reason=str(exc))
            results.append(record);print(record,flush=True)
    out=base/'fresh-rotated-cause-20261013-v1';out.mkdir(exist_ok=False);(out/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
if __name__=='__main__':main()
