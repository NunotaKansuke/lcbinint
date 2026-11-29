"""Native single-grid residual parity, value invariance, and trace cost."""
import json,os,math,time,hashlib
from pathlib import Path
import numpy as np
from .probe_build import activate
from .endpoint_total_residual_audit import estimate


def main():
    for key in list(os.environ):
        if key.startswith('LCBININT_') and key!='LCBININT_PROBE_BUILD':os.environ.pop(key)
    os.environ['LCBININT_BOUNDARY_DIAGNOSTICS']='1';os.environ['LCBININT_DIAGNOSTIC_DISABLE_COMPONENT_REFINEMENT']='1'
    lc=activate();n=lc._lcbinint;items=[];sources=[]
    for name in ('cartesian-residual-diagnostic-20261013-v2','cartesian-endpoint-holdout-20261013-v1'):
        path=Path('tests/diagnostics/results/recal2026')/name/'traces.json';sources.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        items.extend(t for t in json.loads(path.read_text()) if t['input']['c']==0)
    def run(item):
        r=item['input'];return n.binary_cartesian_trace(r['x'],r['y'],s=r['s'],q=1/r['q'],rho=r['rho'],source_bins=r['nbin'])
    comparisons=[]
    os.environ['LCBININT_ROW_RESIDUAL_DIAGNOSTICS']='1'
    for item in items:
        out=run(item);actual=out['row_residual_candidate'];expected=estimate(item['events'])
        for k in ('endpoint','smooth','smooth_absolute','panels','gap_panels','unresolved_rows','max_fourth_defect'):
            assert math.isclose(actual[k],expected[k],rel_tol=1e-9,abs_tol=1e-18),(k,actual[k],expected[k])
        assert math.isclose(actual['gap'],expected['gap_residual'],rel_tol=1e-9,abs_tol=1e-18)
        assert not actual['certified']
        os.environ.pop('LCBININT_ROW_RESIDUAL_DIAGNOSTICS');baseline=run(item);os.environ['LCBININT_ROW_RESIDUAL_DIAGNOSTICS']='1'
        assert out['magnification']==baseline['magnification']==item['input']['magnification']
        comparisons.append(dict(key=item['input']['key'],magnification=out['magnification'],candidate=actual))
    # Interleave distinct geometries so this diagnostic timing includes rebuilding
    # geometry instead of measuring only repeated calls at one fixed lens.
    order=sorted(items,key=lambda item:(item['input']['position'],item['input']['nbin'],item['input']['s']))
    timings=[]
    for repeat in range(7):
        pair={}
        for enabled in ((False,True) if repeat%2==0 else (True,False)):
            if enabled:os.environ['LCBININT_ROW_RESIDUAL_DIAGNOSTICS']='1'
            else:os.environ.pop('LCBININT_ROW_RESIDUAL_DIAGNOSTICS',None)
            start=time.perf_counter()
            for item in order:run(item)
            pair[str(enabled)]=time.perf_counter()-start
        timings.append(pair)
    base=float(np.median([p['False'] for p in timings]));new=float(np.median([p['True'] for p in timings]))
    out=Path('tests/diagnostics/results/recal2026/native-row-residual-20261013-v1');out.mkdir(exist_ok=False)
    result=dict(cases=len(items),model_parity_checks=len(items),exact_value_checks=len(items),comparisons=comparisons,timings=timings,baseline_seconds=base,candidate_seconds=new,relative_cost=new/base,timing_scope='40 traced uniform-source evaluations, changing lens geometries, boundary recording enabled in both paths; Python trace allocation included; not production acceptance timing',extra_image_roots=0,extra_lens_map_queries=0,extra_work_evidence='Source inspection: row model consumes only completed boundary trace events',sources=sources,native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print({k:v for k,v in result.items() if k not in ('comparisons','timings','sources')})

if __name__=='__main__':main()
