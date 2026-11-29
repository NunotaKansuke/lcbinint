"""Small, frozen LD matrix for diagnosing polar estimator components."""
import argparse, csv, hashlib, importlib.util, json, os, random, statistics
from pathlib import Path
from polar_local_adaptive_check import ROOT

OUT = Path(os.environ.get('POLAR_ESTIMATOR_OUT',ROOT/'tests/diagnostics/results/recal2026/polar-estimator-small-20261014'))
FIELDS = ['smooth_angular_error','topology_angular_error','seed_angular_error',
          'coverage_angular_error','cap_angular_error','radial_error_indicator']

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--phase',required=True)
    ap.add_argument('--native',type=Path);args=ap.parse_args()
    os.sched_setaffinity(0,{0});OUT.mkdir(parents=True,exist_ok=True)
    matrix_path=OUT/'matrix.json'
    if not matrix_path.exists():
        old=ROOT/'tests/diagnostics/results/recal2026/polar-maturity-20261014'
        frozen=json.loads((old/'validation.json').read_text())
        refs={(r['cohort'],str(r['id'])):r for r in frozen['references']}
        for r in json.loads((old/'reference-refinements.json').read_text()):
            refs[r['cohort'],str(r['id'])]=r
        eligible=[]
        for inp in frozen['inputs']:
            ref=refs[inp['cohort'],str(inp['geom_id'])]
            if float(inp['c'])>0 and ref['valid']:
                eligible.append(dict(input=inp,reference=ref.get('fine',ref.get('old',{}).get('fine'))))
        selected=random.Random(202610140611).sample(eligible,48)
        matrix_path.write_text(json.dumps(dict(seed=202610140611,eligible=len(eligible),
            reference_scope='frozen independently refined VBM; stability is empirical, not a certificate',
            cases=selected),indent=2)+'\n')
    matrix=json.loads(matrix_path.read_text())
    with (OUT/'input.tsv').open('w') as f:
        for i,case in enumerate(matrix['cases']):
            inp=case['input'];f.write('\t'.join([str(i)]+[str(inp[k]) for k in ('s','q','rho','time','y','c')])+'\n')
    native_path=args.native or next((ROOT/'build-adaptive-production').glob('_lcbinint*.so'))
    spec=importlib.util.spec_from_file_location('_lcbinint',native_path)
    native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
    rows=[]
    for i,case in enumerate(matrix['cases']):
        inp={k:float(v) if k in ('s','q','rho','time','y','c') else v for k,v in case['input'].items()}
        for target in [1e-3,1e-4]:
            got=native.binary_adaptive_polar_flux(inp['time'],inp['y'],s=inp['s'],q=1/inp['q'],rho=inp['rho'],
                limb_darkening=native.LimbDarkening(inp['c'],0),relative_tolerance=target)
            error=abs(got['magnification']/case['reference']-1)
            rows.append(dict(index=i,id=inp['geom_id'],target=target,result=got,relative_error=error,
                false_accept=bool(got['estimated_target_met'] and error>target)))
    groups=[]
    for target in [1e-3,1e-4]:
        rs=[r for r in rows if r['target']==target]
        groups.append(dict(target=target,conditions=len(rs),accepted=sum(r['result']['estimated_target_met'] for r in rs),
            false_accepts=sum(r['false_accept'] for r in rs),
            median_actual_over_target=statistics.median(r['relative_error']/target for r in rs),
            median_columns=statistics.median(r['result']['evaluated_columns'] for r in rs),
            error_shares={k:statistics.mean(r['result'][k]/r['result']['error_indicator'] for r in rs) for k in FIELDS}))
    payload=dict(groups=groups,rows=rows,native_sha256=hashlib.sha256(native_path.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256((ROOT/'src/lcbinint/magnification/adaptive_polar_impl.inc').read_bytes()).hexdigest(),
        certified=False,complete_error_model=False)
    (OUT/(args.phase+'.json')).write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps(groups,indent=2))

if __name__=='__main__':main()
