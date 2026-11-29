"""Audit an optimization against the frozen independent polar references."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time
from polar_local_adaptive_check import load_native, ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--name', required=True)
    args = parser.parse_args()
    if '/' in args.name:
        parser.error('use a simple candidate name')
    os.sched_setaffinity(0, {0})
    old = ROOT/'tests/diagnostics/results/recal2026/polar-maturity-20261014'
    out = ROOT/'tests/diagnostics/results/recal2026/polar-speed-20261014'/args.name
    out.mkdir(exist_ok=True)
    frozen = json.loads((old/'validation.json').read_text())
    inputs = {(r['cohort'],str(r['geom_id'])):r for r in frozen['inputs']}
    refs = {(r['cohort'],str(r['id'])):r for r in frozen['references']}
    for row in json.loads((old/'reference-refinements.json').read_text()):
        refs[row['cohort'],str(row['id'])] = row
    native = load_native()
    rows = []
    started = time.monotonic()
    for index, (key, inp) in enumerate(inputs.items()):
        ref = refs[key]
        s,q,rho,x,y,c = [float(inp[k]) for k in ('s','q','rho','time','y','c')]
        for target in (1e-3,1e-4,1e-5):
            record = dict(id=key[1],cohort=key[0],target=target,reference_valid=ref['valid'])
            try:
                result = native.binary_adaptive_polar_flux(x,y,s=s,q=1/q,rho=rho,
                    limb_darkening=native.LimbDarkening(c,0),relative_tolerance=target)
                reference_value = ref.get('fine', ref.get('old', {}).get('fine'))
                error = abs(result['magnification']/reference_value-1) if reference_value is not None else None
                record.update(result=result,relative_error=error,
                    reference_disagreement=bool(ref['valid'] and result['estimated_target_met'] and error>target),
                    contract=(not result['estimated_target_met'] or result['error_indicator']<=result['requested_error_budget'])
                        and result['error_indicator']==result['angular_error_indicator']+result['radial_error_indicator'])
            except Exception as exc:
                record['exception'] = str(exc)
            rows.append(record)
        if (index+1)%32==0:
            print(args.name,'independent validation',index+1,'/',len(inputs),flush=True)
    summary=dict(conditions=len(rows),accepted=sum(r.get('result',{}).get('estimated_target_met',False) for r in rows),
        false_accepts=sum(r.get('reference_disagreement',False) for r in rows),
        contract_failures=sum(not r.get('contract',False) for r in rows),
        exceptions=[r for r in rows if 'exception' in r],
        uncertain_reference_conditions=sum(not r['reference_valid'] for r in rows),
        seconds=time.monotonic()-started,certified=False,complete_error_model=False)
    payload=dict(summary=summary,rows=rows,native_path=native.__file__,
        source_sha256=hashlib.sha256((ROOT/'src/lcbinint/magnification/adaptive_polar_impl.inc').read_bytes()).hexdigest(),
        roots_sha256=hashlib.sha256((ROOT/'src/lcbinint/magnification/adaptive_polar_roots.hpp').read_bytes()).hexdigest(),
        polynomial_sha256=hashlib.sha256((ROOT/'src/lcbinint/magnification/adaptive_polar_polynomial.hpp').read_bytes()).hexdigest(),
        native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
        reference_input_sha256=hashlib.sha256((old/'validation.json').read_bytes()).hexdigest(),
        refined_reference_sha256=hashlib.sha256((old/'reference-refinements.json').read_bytes()).hexdigest())
    (out/'independent-validation.json').write_text(json.dumps(payload,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)
    return int(summary['false_accepts']>0 or summary['contract_failures']>0 or bool(summary['exceptions']))


if __name__ == '__main__':
    raise SystemExit(main())
