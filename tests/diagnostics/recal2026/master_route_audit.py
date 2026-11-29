"""Check default kernels against the preserved original master build."""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--worker',choices=('master','current'));a=ap.parse_args()
    out=Path('tests/diagnostics/results/recal2026/master-route-isolation-20261012-v1')
    if not a.worker:
        out.mkdir(exist_ok=False)
        for mode,build in [('master','build-seed-initial-comparison-20261012/native'),('current','build-master-main-20261012')]:
            env={k:v for k,v in os.environ.items() if not k.startswith('LCBININT_')}
            env.update(LCBININT_PROBE_BUILD=str(Path(build).resolve()),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
            subprocess.run([sys.executable,'-m',__spec__.name,'--worker',mode],env=env,check=True,timeout=60)
        old=json.loads((out/'master.json').read_text());new=json.loads((out/'current.json').read_text())
        assert old['inputs']==new['inputs']
        result=dict(cases=len(old['values']),value_mismatches=sum(x!=y for x,y in zip(old['values'],new['values'])),acceptance_mismatches=sum(x!=y for x,y in zip(old['accepted'],new['accepted'])),old_native_sha256=old['native_sha256'],current_native_sha256=new['native_sha256'])
        (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(result)
        assert not result['value_mismatches'] and not result['acceptance_mismatches']
        return
    from .probe_build import activate
    lc=activate();import numpy as np
    saved=json.loads(Path('tests/diagnostics/results/recal2026/seed-cost-fix-validation-high-20261012-v1/baseline.json').read_text())['rows'];inputs=[];values=[];accepted=[]
    for row in saved:
        spec=row['input']
        if spec['nbin']!=256:continue
        c=spec['case'];curve=lc.LightCurve(lens='binary',options=lc.Options(coordinates='vbm',nbin=256,max_source_bins=256,inverse_ray_grid=spec['grid'],point_source_threshold=0.,hexadecapole_threshold=0.,adaptive_hex_threshold=0.))
        info=curve.info(np.array([c['x']]),t0=0.,tE=1.,u0=c['y'],alpha=0.,s=c['s'],q=c['q'],rho=c['rho'],limb_darkening_c=.5)
        inputs.append(spec);values.append(float(info.finite_source_magnifications[0]));accepted.append(bool(info.finite_source_converged[0]))
    (out/(a.worker+'.json')).write_text(json.dumps(dict(inputs=inputs,values=values,accepted=accepted,native_sha256=hashlib.sha256(Path(lc._lcbinint.__file__).read_bytes()).hexdigest()),indent=2)+'\n')

if __name__=='__main__':main()
