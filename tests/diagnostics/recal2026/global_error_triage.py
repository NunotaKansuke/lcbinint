"""Small master-route ablations; investigation only, no runtime convergence gate."""
import argparse,hashlib,json,os,subprocess,sys,time
from pathlib import Path
MODES=('normal','no_outer','no_limb','no_component_refinement')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);parser.add_argument('--worker',choices=MODES);parser.add_argument('--positions',nargs='+',type=int,default=[0,2]);args=parser.parse_args()
    source_path=Path('tests/diagnostics/results/recal2026/boundary-indicator-20261012-v2/diagnostic.json')
    saved=json.loads(source_path.read_text())
    selected=[r for r in saved['rows'] if r['position'] in args.positions]
    if args.worker is None:
        args.output.mkdir(exist_ok=False)
        for mode in MODES:
            with (args.output/(mode+'.log')).open('w') as log:
                subprocess.run([sys.executable,'-m','tests.diagnostics.recal2026.global_error_triage','--output',str(args.output),'--worker',mode],stdout=log,stderr=subprocess.STDOUT,check=True)
        results={mode:json.loads((args.output/(mode+'.json')).read_text()) for mode in MODES}
        keys=[r['key'] for r in results['normal']['rows']]
        assert all([r['key'] for r in result['rows']]==keys for result in results.values())
        summary=dict(modes=results,input_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),scope='5 near-caustic geometries, 2 positions, 2 brightness profiles, nbin 16/64, Cartesian/Polar; VBM references reused; ablations are not additive error decomposition')
        (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        print('evaluations',sum(len(v['rows']) for v in results.values()),flush=True);return
    for key in list(os.environ):
        if key.startswith('LCBININT_') and key!='LCBININT_PROBE_BUILD':os.environ.pop(key)
    flag=dict(no_outer='LCBININT_DISABLE_BENNETT_OUTER',no_limb='LCBININT_DIAGNOSTIC_DISABLE_BENNETT_LIMB',no_component_refinement='LCBININT_DIAGNOSTIC_DISABLE_COMPONENT_REFINEMENT').get(args.worker)
    if flag:os.environ[flag]='1'
    from .probe_build import activate
    lc=activate();import numpy as np
    rows=[]
    for r in selected:
        for grid in ('cartesian','polar'):
            options=lc.Options(coordinates='vbm',nbin=r['nbin'],max_source_bins=r['nbin'],inverse_ray_grid=grid,caustic_bins=1400,point_source_threshold=0.,hexadecapole_threshold=0.,adaptive_hex_threshold=0.)
            curve=lc.LightCurve(lens='binary',options=options)
            params=dict(t0=0.,tE=1.,u0=r['y'],alpha=0.,s=r['s'],q=r['q'],rho=r['rho'],limb_darkening_c=r['c'])
            curve.info(np.array([r['x']]),**dict(params,u0=r['y']+.17*r['rho']))
            start=time.perf_counter();info=curve.info(np.array([r['x']]),**params);elapsed=time.perf_counter()-start
            value=float(info.finite_source_magnifications[0]);row={k:r[k] for k in ('s','q','x','y','rho','c','nbin','position','reference','reference_stability')}
            row.update(method_name=info.finite_source_method_names[0],grid=grid,key=[r['s'],r['q'],r['position'],r['c'],r['nbin'],grid],magnification=value,absolute_error=abs(value-r['reference']),seconds=elapsed)
            rows.append(row)
    (args.output/(args.worker+'.json')).write_text(json.dumps(dict(rows=rows,native_sha256=hashlib.sha256(Path(lc._lcbinint.__file__).read_bytes()).hexdigest(),native_path=lc._lcbinint.__file__,flags={} if flag is None else {flag:'1'},operation_label={'normal':'master production route','no_outer':'disable Eq15','no_limb':'disable Cartesian boundary-root refinement only; Bennett weights retained; no effect on Polar','no_component_refinement':'disable Cartesian narrow-component refinement only'}[args.worker],threads=1),indent=2)+'\n')
    print(args.worker,len(rows),sum(r['seconds'] for r in rows),flush=True)

if __name__=='__main__':main()
