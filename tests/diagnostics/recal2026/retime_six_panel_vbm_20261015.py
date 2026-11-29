"""Retiming only: reuse the established direct VBM call and reference join."""
import argparse,csv,hashlib,importlib.metadata,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(Path(__file__).parent))
import polar_matched_six_panel_20261015 as matched

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path);p.add_argument('--worker',type=Path);a=p.parse_args()
    os.sched_setaffinity(0,{0});os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    from VBMicrolensing import VBMicrolensing
    if a.worker:
        solver=VBMicrolensing();solver.a2=0
        rows=json.loads(a.worker.read_text());records=[]
        for r in rows:records.extend(matched.time_vbm_row(r,solver))
        print(json.dumps(records),flush=True);return
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    inputs=matched.read_inputs();old=matched.read_tsv(ROOT/'figures/recal2026/polar-relative-matched-six-panel-20261015/joined.tsv')
    import inspect
    backend=Path(inspect.getfile(VBMicrolensing))
    identity=dict(inputs_sha256=matched.sha256(matched.INPUTS),backend=str(backend),backend_sha256=matched.sha256(backend),vbm_version=importlib.metadata.version('VBMicrolensing'),source_sha256=matched.sha256(Path(__file__)),helper_sha256=matched.sha256(Path(matched.__file__)),cpu=0,threads=1,warmup=1,repeats=3,Tol=1e-12,RelTol=[1e-3,1e-4],timing='Direct Python binding; object setup excluded; per input warm1 median3, same existing six-panel protocol. Native measured separately on CPU0.')
    target=out/'identity.json'
    if target.exists() and json.loads(target.read_text())!=identity:raise RuntimeError('Identity mismatch; use new output')
    target.write_text(json.dumps(identity,indent=2)+'\n');allrows=[];started=time.monotonic()
    for i in range(0,len(inputs),32):
        batch=inputs[i:i+32];ip=out/f'{i//32:04d}-input.json';op=out/f'{i//32:04d}-timings.json';ip.write_text(json.dumps(batch))
        if op.exists():rows=json.loads(op.read_text())
        else:
            done=subprocess.run([sys.executable,__file__,'--worker',str(ip)],capture_output=True,text=True,timeout=180,check=True)
            rows=json.loads(done.stdout);op.write_text(json.dumps(rows)+'\n')
        expected={(r['geom_id'],float(t))for r in batch for t in matched.TARGETS}
        assert {(r['sample_id'],float(r['target']))for r in rows}==expected and len(rows)==len(expected)
        allrows.extend(rows);status=dict(completed=len(allrows)//2,total=len(inputs),seconds=time.monotonic()-started)
        (out/'status.json').write_text(json.dumps(status)+'\n');print(status,flush=True)
    bykey={(r['sample_id'],float(r['target'])):r for r in allrows}
    for r in old:
        t=bykey[r['geom_id'],float(r['target'])];r['vbm_ms']=t['ms'];r['vbm_magnification']=t['magnification']
    with (out/'joined.tsv').open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(old[0]),delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(old)
    (out/'timings.json').write_text(json.dumps(allrows)+'\n');(out/'complete.json').write_text(json.dumps(dict(rows=len(allrows),seconds=time.monotonic()-started))+'\n')
if __name__=='__main__':main()
