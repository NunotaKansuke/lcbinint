"""Frozen retained-polar accuracy audit, including a new geometry holdout.

No reference or cohort data is visible to the integration controller.
"""
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
import VBMicrolensing
from polar_local_adaptive_check import load_native, ROOT

OUT = ROOT / 'tests/diagnostics/results/recal2026/polar-maturity-20261014'
SEED = 20261014091

def main():
    native = load_native()
    prior = json.loads((OUT.parent / 'polar-local-adaptive-20261014/inputs.json').read_text())
    rng = random.Random(SEED)
    fresh = []
    for i in range(80):
        if i == 48:
            rng = random.Random(SEED+1)
        s = rng.uniform(.6, 2.5)
        q = 10 ** rng.uniform(-4, 0)
        rho = 10 ** rng.uniform(-3, -.5)
        if i % 3 == 0:
            x, y = rho*rng.uniform(-2, 2), rho*rng.uniform(-2, 2)
            group = 'central'
        elif i % 3 == 1:
            x = rng.choice([-1, 1])*(s-1/s) + rho*rng.uniform(-2, 2)
            y = rho*rng.uniform(-2, 2)
            group = 'planetary_candidate'
        else:
            x, y = rng.uniform(-1, 1), rng.uniform(-1, 1)
            group = 'general'
        for c in ([0., .25] if i % 2 == 0 else [.75, 1.]):
            prefix = 'new' if i < 48 else 'confirmation'
            fresh.append(dict(geom_id=f'{prefix}-{i}-{c}', cohort='new_holdout' if i < 48 else 'confirmation_holdout',
                group=group, s=s, q=q, rho=rho, time=x, y=y, c=c))
    inputs = prior + fresh
    (OUT/'validation-inputs.json').write_text(json.dumps(inputs, indent=2))
    rows = []
    references = []
    resume = OUT/'validation.json'
    if resume.exists():
        saved = json.loads(resume.read_text())
        if saved['inputs'] != inputs[:len(saved['inputs'])]:
            raise RuntimeError('resume input mismatch')
        references = saved['references']
        if saved['native_sha256'] == hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest():
            rows = saved['rows']
        else:
            (OUT/f"validation-{saved['native_sha256'][:12]}.json").write_text(resume.read_text())
    completed = len(rows)//3
    started = time.perf_counter()
    for i, inp in enumerate(inputs):
        if i < completed:
            continue
        s,q,rho,x,y,c = [float(inp[k]) for k in ('s','q','rho','time','y','c')]
        if i < len(references):
            ref1,ref,stability,ref_valid = [references[i][k] for k in ('coarse','fine','relative_stability','valid')]
        else:
            vbm = VBMicrolensing.VBMicrolensing()
            vbm.a1 = c
            call_ref = vbm.BinaryMagDark if c else vbm.BinaryMag
            vbm.RelTol = 1e-7
            vbm.Tol = 1e-12
            ref1 = call_ref(s,q,-x,y,rho,1e-12)
            vbm.RelTol = 1e-9
            ref = call_ref(s,q,-x,y,rho,1e-12)
            stability = abs(ref1/ref-1)
            ref_valid = math.isfinite(ref) and ref > 0 and stability < 2e-7
            references.append(dict(id=inp['geom_id'], cohort=inp['cohort'],
                coarse=ref1, fine=ref, relative_stability=stability, valid=ref_valid))
        for tol in (1e-3, 1e-4, 1e-5):
            begin = time.perf_counter()
            try:
                result = native.binary_adaptive_polar_flux(x,y,s=s,q=1/q,rho=rho,
                    limb_darkening=native.LimbDarkening(c,0), relative_tolerance=tol)
                error = abs(result['magnification']/ref-1)
                contract = not result['estimated_target_met'] or (
                    result['error_indicator'] <= result['requested_error_budget'] and
                    result['error_indicator'] == result['angular_error_indicator']+result['radial_error_indicator'])
                rows.append(dict(id=inp['geom_id'], cohort=inp['cohort'], target=tol,
                    reference=ref, reference_valid=ref_valid, relative_error=error,
                    contract=contract, ms=(time.perf_counter()-begin)*1000, result=result))
            except Exception as exc:
                rows.append(dict(id=inp['geom_id'],cohort=inp['cohort'], target=tol,
                    reference=ref,reference_valid=ref_valid,exception=str(exc)))
        if (i+1)%12 == 0 or i+1 == len(inputs):
            payload=dict(seed=SEED, inputs=inputs, references=references, rows=rows,
                native_path=native.__file__, native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
                source_sha256=hashlib.sha256((ROOT/'src/lcbinint/magnification/adaptive_polar_impl.inc').read_bytes()).hexdigest(),
                seconds=time.perf_counter()-started)
            (OUT/'validation.json').write_text(json.dumps(payload,indent=2))
            false=sum(bool(r.get('reference_valid') and r.get('result',{}).get('estimated_target_met') and r.get('relative_error',0)>r['target']) for r in rows)
            print('inputs',i+1,'rows',len(rows),'false_accepts',false,flush=True)
    return 0

if __name__ == '__main__':
    sys.exit(main())
