"""Single-epoch public binary light-curve comparison on the saved six-panel corpus."""
import csv, hashlib, json, os, platform, statistics, subprocess, sys, time
from importlib.metadata import version
from pathlib import Path
import numpy as np

out = Path(__file__).resolve().parent
root = out.parents[2]
build = root / 'build-accuracy-20261127/algebraic'
sys.meta_path[:] = [x for x in sys.meta_path if 'editable' not in str(x)]
sys.path.insert(0, str(build))
import lcbinint as lc
import VBMicrolensing as V
assert Path(lc._native.__file__).resolve().is_relative_to(build)
source = out.parent / 'adaptive-vbm-six-panel-20261014/inputs.tsv'
fixes = out.parent / 'polar-relative-matched-six-panel-20261015/reference-adjudications.tsv'
def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
rows = read(source)
ref = {r['geom_id']:float(r['adjudicated_reference']) for r in read(fixes)}
sha = subprocess.check_output(['git','-C',str(root/'experiments/algebraic_boundary'),'rev-parse','HEAD'],text=True).strip()
assert sha.startswith('2643b747')
pilot = '--pilot' in sys.argv
if pilot:
    rows = rows[:8]+rows[3500:3510]+rows[-8:]
else:
    (out/'provenance.json').write_text(json.dumps(dict(commit=sha,native=str(lc._native.__file__),native_sha256=digest(Path(lc._native.__file__)),script=digest(Path(__file__)),inputs=digest(source),adjudications=digest(fixes),vbm=version('VBMicrolensing'),host=platform.node(),cpu=sorted(os.sched_getaffinity(0)),atol=1e-12,reltol=[1e-3,1e-4],timing='single epoch, warm 1 median 3, public LightCurve and BinaryLightCurve, one CPU; object and input setup excluded'),indent=2)+'\n')
models={}; fields=['geom_id','profile','target','q','rho','a_finite','mu','vbm','converged','lc_us','vbm_us','ratio','error','message']
with (out/('pilot.tsv' if pilot else 'measurements.tsv')).open('w',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=fields,delimiter='\t');writer.writeheader()
    for r in rows:
        s,q,rho,y,t,c=[float(r[k]) for k in ('s','q','rho','y','time','c')]
        epoch=np.array([t]);ts=epoch.tolist()
        p=dict(s=s,q=q,rho=rho,u0=-y,t0=0.,tE=1.,alpha=0.)
        vp=[np.log(s),np.log(q),-y,0.,np.log(rho),0.,0.]
        reference=ref.get(r['geom_id'],float(r['reference']))
        for target in (1e-3,1e-4):
            key=(c,target)
            if key not in models:
                solver=V.VBMicrolensing();solver.Tol=1e-12;solver.RelTol=target;solver.a1=c
                models[key]=(lc.LightCurve(lens='binary',ld_c=c,options=lc.Options(coordinates='vbm',finite_source_backend='algebraic_boundary',binary_integration_chart='angular',finite_source_tol=1e-12,finite_source_reltol=target)),solver)
            model,v=models[key]
            result=dict(geom_id=r['geom_id'],profile=r['profile'],target=target,q=q,rho=rho,a_finite=reference)
            try:
                times=[[],[]]
                for rep in range(4):
                    for i in ((0,1) if (rep+int(r['geom_id']))%2 else (1,0)):
                        start=time.perf_counter_ns()
                        if i==0: a=model(epoch,p)
                        else: b=v.BinaryLightCurve(vp,ts)
                        dt=(time.perf_counter_ns()-start)/1000
                        if rep:times[i].append(dt)
                l,vb=map(statistics.median,times);mu=float(a.magnifications[0])
                result.update(mu=mu,vbm=float(b[0][0]),converged=int(a.value_converged[0]),lc_us=l,vbm_us=vb,ratio=vb/l,error=abs(mu-reference)/reference)
            except Exception as e: result['message']=str(e)
            writer.writerow(result)
        if int(r['geom_id'])%100==0:stream.flush()
