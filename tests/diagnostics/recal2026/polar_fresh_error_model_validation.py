"""Fresh geometry validation with bounded independent-process references."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time


def reference_probe(inp):
    import VBMicrolensing
    v=VBMicrolensing.VBMicrolensing()
    v.a1=inp['c']; v.RelTol=inp['reference_tolerance']; v.Tol=1e-12
    call=v.BinaryMagDark if inp['c'] else v.BinaryMag
    value=call(inp['s'],inp['q'],-inp['time'],inp['y'],inp['rho'],1e-12)
    print(json.dumps(dict(value=value)),flush=True)


def main():
    from polar_local_adaptive_check import ROOT,load_native
    parser=argparse.ArgumentParser()
    parser.add_argument('--name',required=True)
    parser.add_argument('--geometries',type=int,default=48)
    parser.add_argument('--seed',type=int,default=202610140203)
    parser.add_argument('--q-min',type=float,default=1e-4)
    parser.add_argument('--rho-min',type=float,default=10**-4.5)
    parser.add_argument('--references',type=Path,help='Reuse identical independently generated references')
    args=parser.parse_args()
    if '/' in args.name or args.geometries<1 or not 0<args.q_min<=1 or not 0<args.rho_min<=1: parser.error('invalid output name or geometry count')
    os.sched_setaffinity(0,{0})
    os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    native=load_native()
    out=ROOT/'tests/diagnostics/results/recal2026/polar-quadrature-rework'/args.name
    out.mkdir(parents=True,exist_ok=True)
    rng=random.Random(args.seed); inputs=[]
    for i in range(args.geometries):
        s=10**rng.uniform(math.log10(.2),math.log10(4.0)); q=10**rng.uniform(math.log10(args.q_min),0); rho=10**rng.uniform(math.log10(args.rho_min),0)
        if i%3==0:
            x,y=rho*rng.uniform(-2,2),rho*rng.uniform(-2,2); group='central'
        elif i%3==1:
            x=rng.choice([-1,1])*(s-1/s)+rho*rng.uniform(-2,2)
            y=rho*rng.uniform(-2,2); group='planetary_candidate'
        else:
            x,y=rng.uniform(-1,1),rng.uniform(-1,1); group='general'
        for c in (0.,.75,1.):
            inputs.append(dict(id=f'fresh-{i}-{c}',group=group,s=s,q=q,rho=rho,time=x,y=y,c=c))
    source=ROOT/'src/lcbinint/magnification/adaptive_polar_impl.inc'
    identity=dict(seed=args.seed,inputs=inputs,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
                  source_files={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [
                      source,ROOT/'src/lcbinint/magnification/adaptive_polar_roots.hpp',
                      ROOT/'src/lcbinint/magnification/adaptive_polar_polynomial.hpp',
                      ROOT/'src/lcbinint/magnification/probe_diagnostics.hpp',
                      ROOT/'src/lcbinint/magnification/finite_source_magnifier.cpp',ROOT/'python/bind_lc.cpp']})
    reference_cache=None
    if args.references:
        reference_cache=json.loads(args.references.read_text())
        if reference_cache['inputs']!=inputs: raise RuntimeError('cached reference input mismatch')
        identity['reference_cache_sha256']=hashlib.sha256(args.references.read_bytes()).hexdigest()
    old=out/'validation.json'; refs=[]; rows=[]
    if old.exists():
        saved=json.loads(old.read_text())
        if any(saved[k]!=v for k,v in identity.items()): raise RuntimeError('validation identity changed')
        refs=saved['references']; rows=saved['rows']
    (out/'source.inc').write_bytes(source.read_bytes())
    started=time.monotonic()
    def save():
        summary=dict(conditions=len(rows),accepted=sum(r.get('result',{}).get('estimated_target_met',False) for r in rows),
            validated_reference_conditions=sum(r['reference_valid'] for r in rows),
            uncertain_reference_conditions=sum(not r['reference_valid'] for r in rows),
            false_accepts=sum(r.get('false_accept',False) for r in rows),
            exceptions=sum('exception' in r for r in rows),
            contract_failures=sum(not r.get('contract',False) for r in rows),
            seconds=time.monotonic()-started,certified=False,complete_error_model=False)
        payload=dict(**identity,references=refs,rows=rows,summary=summary)
        old.write_text(json.dumps(payload,indent=2)+'\n')
        return summary
    for index,inp in enumerate(inputs):
        if index<len(refs): continue
        ref=dict(id=inp['id'],values=[],valid=False)
        if reference_cache is not None:
            ref=reference_cache['references'][index]
        for tol in (() if reference_cache is not None else (1e-7,1e-9)):
            request=dict(inp,reference_tolerance=tol)
            try:
                completed=subprocess.run([sys.executable,str(Path(__file__).resolve()),'reference',json.dumps(request)],
                    capture_output=True,text=True,timeout=5,check=True)
                value=json.loads(completed.stdout.strip().splitlines()[-1])['value']
                ref['values'].append(dict(tolerance=tol,value=value))
            except subprocess.TimeoutExpired:
                ref['values'].append(dict(tolerance=tol,status='timeout_5s'))
            except Exception as exc:
                ref['values'].append(dict(tolerance=tol,status=str(exc)))
        if all('value' in r for r in ref['values']):
            coarse,fine=[r['value'] for r in ref['values']]
            if math.isfinite(fine) and fine>0:
                ref['value']=fine; ref['relative_stability']=abs(coarse/fine-1)
                ref['valid']=ref['relative_stability']<2e-7
        refs.append(ref)
        for target in (1e-3,1e-4,1e-5):
            record=dict(id=inp['id'],target=target,reference_valid=ref['valid'])
            try:
                result=native.binary_adaptive_polar_flux(inp['time'],inp['y'],s=inp['s'],q=1/inp['q'],rho=inp['rho'],
                    limb_darkening=native.LimbDarkening(inp['c'],0),relative_tolerance=target)
                error=abs(result['magnification']/ref['value']-1) if 'value' in ref else None
                record.update(result=result,relative_error=error,
                    false_accept=bool(ref['valid'] and result['estimated_target_met'] and error>target),
                    contract=(not result['estimated_target_met'] or result['error_indicator']<=result['requested_error_budget'])
                        and result['error_indicator']==result['angular_error_indicator']+result['radial_error_indicator'])
            except Exception as exc: record['exception']=str(exc)
            rows.append(record)
        summary=save()
        if (index+1)%8==0 or index+1==len(inputs):
            print('fresh references',index+1,'/',len(inputs),'false_accepts',summary['false_accepts'],flush=True)
    summary=save();print(json.dumps(summary,indent=2),flush=True)
    return int(summary['false_accepts'] or summary['exceptions'] or summary['contract_failures'])


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='reference': reference_probe(json.loads(sys.argv[2]))
    else: raise SystemExit(main())
