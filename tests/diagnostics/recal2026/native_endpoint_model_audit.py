"""C++/Python endpoint model parity and bounded batch timing."""
import os,json,time,hashlib,math
from pathlib import Path
import numpy as np
from .probe_build import activate
from .lens_endpoint_model_audit import chains,fast_model


def main():
    lc=activate();native=lc._lcbinint;panels=[];sources=[]
    for name in ('cartesian-residual-diagnostic-20261013-v2','cartesian-endpoint-holdout-20261013-v1'):
        path=Path('tests/diagnostics/results/recal2026')/name/'traces.json';sources.append(dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        for item in json.loads(path.read_text()):
            if item['input']['c']!=0:continue
            for direction,es in chains(item['events']):
                h=es[0]['cell_spacing'];panels.append([*[e['midpoint_area']/h for e in es],h,es[0]['outer_weight'],es[1]['outer_weight']])
    predictions=native._outer_endpoint_models(panels);differences=[]
    for p,v in zip(panels,predictions):
        expected=fast_model(np.array(p[:4]),p[4],p[5:]);assert bool(v[0])==(expected is not None)
        if expected is not None:
            assert abs(v[1]-expected['eta'])<1e-9
            assert abs(v[2]-expected['residual'])<1e-10*max(p[:4])*p[4]
            assert abs(v[3]-expected['fourth_defect'])<1e-9
            differences.append(abs(v[2]-expected['residual']))
    invalid=[[0,1,2,3,1,1,1],[1,2,3,4,0,1,1],[1,float('nan'),2,3,1,1,1],[4,3,2,1,1,1,1]]
    assert all(v[0]==0 for v in native._outer_endpoint_models(invalid))
    samples=[]
    for repeat in range(9):
        start=time.perf_counter()
        for _ in range(100):native._outer_endpoint_models(panels)
        samples.append((time.perf_counter()-start)/100)
    out=Path('tests/diagnostics/results/recal2026/native-endpoint-model-20261013-v1');out.mkdir(exist_ok=False)
    result=dict(panels=len(panels),matched=len(panels),invalid_checks=len(invalid),maximum_absolute_residual_difference=max(differences),batch_seconds_median=float(np.median(samples)),microseconds_per_panel=1e6*float(np.median(samples))/len(panels),timing_scope='Batch helper plus Python input/output conversion; excludes run-chain discovery and integration; no end-to-end speed claim',sources=sources,native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),threads=dict(OMP=os.environ.get('OMP_NUM_THREADS'),OPENBLAS=os.environ.get('OPENBLAS_NUM_THREADS')))
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(result)

if __name__=='__main__':main()
