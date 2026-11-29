"""Resumable coarse-start audit against frozen Cartesian/Polar baselines."""
import csv
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import time

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'tests/diagnostics/results/recal2026/optimization-implementation-20261015'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--name',default='coarse-grid-accuracy')
    parser.add_argument('--current-native',action='store_true')
    parser.add_argument('--cartesian-bins',type=int,default=8)
    parser.add_argument('--polar-bins',type=int,default=2)
    parser.add_argument('--initial-matched',action='store_true')
    parser.add_argument('--radial-allocation',type=float,default=1.0)
    parser.add_argument('--methods',nargs='+',choices=['cartesian','polar'],default=['cartesian','polar'])
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    baseline=OUT/'baseline'
    if not baseline.exists():
        baseline.mkdir()
        for file in ['liblcbinint_magnification.a','liblcbinint_lightcurve.a']:
            shutil.copy2(ROOT/'build-adaptive-production'/file,baseline/file)
        native=next((ROOT/'build-adaptive-production').glob('_lcbinint*.so'))
        shutil.copy2(native,baseline/native.name)
        paths=['src/lcbinint/magnification/finite_source_magnifier.cpp',
            'src/lcbinint/magnification/finite_source_magnifier.hpp',
            'src/lcbinint/magnification/adaptive_polar_impl.inc',
            'src/lcbinint/magnification/adaptive_cartesian_impl.inc',
            'src/lcbinint/magnification/probe_diagnostics.hpp','python/bind_lc.cpp',
            'tests/diagnostics/recal2026/seed_inclusive_cart_polar_runner.cpp']
        identity={}
        for p in paths:
            dest=baseline/'source'/p
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(ROOT/p,dest)
            identity[p]=hashlib.sha256(dest.read_bytes()).hexdigest()
        (baseline/'identity.json').write_text(json.dumps(identity,indent=2)+'\n')
    native=next((ROOT/'build-adaptive-production' if args.current_native else baseline).glob('_lcbinint*.so'))
    os.sched_setaffinity(0,{0})
    for k in list(os.environ):
        if k.startswith('LCBININT_'):os.environ.pop(k)
    os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    if args.initial_matched:os.environ['LCBININT_DIAGNOSTIC_POLAR_INITIAL_MATCHED']='1'
    os.environ['LCBININT_DIAGNOSTIC_POLAR_RADIAL_ALLOCATION']=str(args.radial_allocation)
    for k in ['DIRECTIONAL_ADAPTIVE','LOCAL_ROW_INTERPOLATION','LOCAL_BOUNDARY_STRIPS','LOCAL_VERTICAL_CAPS','DEFECT_CORRECTION']:
        os.environ['LCBININT_DIAGNOSTIC_'+k]='1'
    spec=importlib.util.spec_from_file_location('_lcbinint',native)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    inputs=list(csv.DictReader((ROOT/'figures/recal2026/adaptive-vbm-six-panel-20261014/inputs.tsv').open(),delimiter='\t'))
    refs={r['geom_id']:float(r['reference']) for r in inputs}
    for r in csv.DictReader((ROOT/'figures/recal2026/polar-relative-matched-six-panel-20261015/reference-adjudications.tsv').open(),delimiter='\t'):
        refs[r['geom_id']]=float(r['adjudicated_reference'])
    raw=list(csv.DictReader((ROOT/'tests/diagnostics/results/recal2026/seed-inclusive-cart-polar-20261015/full/raw.tsv').open(),delimiter='\t'))
    cart={(r['sample_id'],float(r['target'])):r for r in raw if r['method']=='cartesian' and r['repeat']=='0'}
    directory=OUT/args.name
    directory.mkdir(exist_ok=True)
    identity=dict(native_sha256=hashlib.sha256(native.read_bytes()).hexdigest(),cartesian_bins=args.cartesian_bins,polar_bins=args.polar_bins,targets=[1e-3,1e-4],inputs=len(inputs),initial_matched=args.initial_matched,radial_allocation=args.radial_allocation,methods=args.methods)
    manifest=directory/'identity.json'
    if manifest.exists():assert json.loads(manifest.read_text())==identity
    else:manifest.write_text(json.dumps(identity,indent=2)+'\n')
    groups={};started=time.monotonic()
    for index,inp in enumerate(inputs):
        path=directory/f'{index:05d}.json'
        if path.exists():rows=json.loads(path.read_text())
        else:
            rows=[]
            for method,bins in [('cartesian',args.cartesian_bins),('polar',args.polar_bins)]:
                if method not in args.methods:continue
                for goal in [1e-3,1e-4]:
                    row=dict(id=inp['geom_id'],profile=inp['profile'],method=method,target=goal)
                    try:
                        function=module.binary_adaptive_flux if method=='cartesian' else module.binary_adaptive_polar_flux
                        result=function(float(inp['time']),float(inp['y']),s=float(inp['s']),q=1/float(inp['q']),rho=float(inp['rho']),
                            limb_darkening=module.LimbDarkening(float(inp['c']),0),relative_tolerance=goal,initial_bins=bins)
                        error=abs(result['magnification']/refs[inp['geom_id']]-1)
                        accepted=result['estimated_target_met']
                        budget=result['requested_error_budget'] if method=='polar' else goal*abs(result['initial_magnification_scale'])
                        contract=not accepted or result['error_indicator']<=budget
                        row.update(result=result,reference_error=error,false_accept=accepted and error>goal,contract=contract)
                    except Exception as e:row.update(exception=str(e),contract=False,false_accept=False)
                    if method=='cartesian':
                        old=cart[(inp['geom_id'],goal)]
                        value=float(old['cold_magnification'])
                        baseline_pass=math.isfinite(value) and old['cold_met']=='1' and abs(value/refs[inp['geom_id']]-1)<=goal
                    else:
                        baseline_pass=True
                    row['baseline_pass']=baseline_pass
                    row['new_failure']=baseline_pass and ('exception' in row or not row.get('result',{}).get('estimated_target_met',False) or row.get('reference_error',math.inf)>goal)
                    rows.append(row)
            pending=path.with_suffix('.new');pending.write_text(json.dumps(rows)+'\n');pending.replace(path)
        for row in rows:
            key=f"{row['profile']}:{row['method']}:{row['target']}"
            g=groups.setdefault(key,dict(conditions=0,accepted=0,false_accepts=[],new_failures=[],exceptions=[],contract_failures=[]))
            g['conditions']+=1;g['accepted']+=row.get('result',{}).get('estimated_target_met',False)
            for field in ['false_accept','new_failure']:
                if row[field]:g['false_accepts' if field=='false_accept' else 'new_failures'].append(row['id'])
            if 'exception' in row:g['exceptions'].append(row['id'])
            if not row['contract']:g['contract_failures'].append(row['id'])
        if (index+1)%64==0 or index+1==len(inputs):
            status=dict(completed=index+1,total=len(inputs),seconds=time.monotonic()-started,groups=groups,status='generated' if index+1==len(inputs) else 'running')
            pending=directory/'summary.new';pending.write_text(json.dumps(status,indent=2)+'\n');pending.replace(directory/'summary.json')
            print(index+1,'/',len(inputs),'seconds',round(status['seconds'],1),'new failures',sum(len(g['new_failures']) for g in groups.values()),flush=True)
    print(json.dumps(groups,indent=2))


if __name__=='__main__':main()
