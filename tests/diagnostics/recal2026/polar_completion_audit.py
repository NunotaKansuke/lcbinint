"""Final completion gate: identities, contracts, independent references, corpus."""
import hashlib
import importlib.util
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'tests/diagnostics/results/recal2026'
OUT=BASE/'polar-completion-audit-20261015'


def read(path):
    return json.loads(path.read_text())


def ld_reference(name,id,coefficient,orders):
    directory=BASE/name
    state=read(directory/'checkpoint.json')
    if state['status']!='generated':
        raise RuntimeError('reference generation incomplete: '+name)
    rows=[next(r for r in state['integrals'] if r['id']==id and r['order']==order)
          for order in orders]
    values=[r['values'][str(coefficient)] for r in rows]
    changes=[abs(b/a-1) for a,b in zip(values,values[1:])]
    if any(change>=2e-7 for change in changes):
        raise RuntimeError('independent LD reference not converged: '+id)
    for key,area in state['areas'].items():
        if not key.startswith(id+':'):continue
        result=area['result'];fine=result['values'][-1]
        if fine['warnings'] or fine['quadrature_indicator']/fine['value']>2e-8 or \
           result['maximum_lens_residual']>1e-30 or \
           any(str(count) not in ('3','5') for count in result['point_counts']):
            raise RuntimeError('uniform-area reference failed: '+key)
    return dict(value=values[-1],orders=orders,values=values,changes=changes,
                method='independent mp50 Green areas and layer-cake LD',
                evidence=str(directory/'checkpoint.json'))


def main():
    identity=read(OUT/'identity.json')
    for file,digest in identity['files'].items():
        if hashlib.sha256((ROOT/file).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('source identity changed: '+file)
    native_path=next((ROOT/'build-adaptive-production').glob('_lcbinint*.so'))
    if hashlib.sha256(native_path.read_bytes()).hexdigest()!=identity['native_sha256']:
        raise RuntimeError('native identity changed')
    references={}
    uniform=read(BASE/'polar-full-accuracy-20261015/independent-uniform.json')
    for entry in uniform:
        result=entry['result'];fine=result['values'][-1]
        if fine['warnings'] or fine['quadrature_indicator']/fine['value']>2e-7:
            raise RuntimeError('uniform adjudication unresolved')
        references[str(entry['id'])]=dict(value=fine['value'],method='independent mp50 Green',
                                         evidence=entry)
    references['1366']=ld_reference('polar-full-ld-adjudication-20261015-v2','1366',.5,[16,32,64])
    references['3486']=ld_reference('polar-full-ld-adjudication-20261015','3486',.5,[8,16,32])
    legacy=ld_reference('polar-independent-ld-legacy-20261015-v3','1868',.5,[16,32,64])
    full=BASE/'polar-full-retained-independent-angular-20261015'
    summary=read(full/'summary.json')
    if summary['status']!='generated' or summary['completed_inputs']!=7216:
        raise RuntimeError('full corpus incomplete')
    adjudications=[]
    total=0
    for path in sorted(full.glob('[0-9]*.json')):
        for row in read(path):
            total+=1
            if not row.get('contract') or not row.get('result',{}).get('estimated_target_met'):
                raise RuntimeError('full-corpus failure: '+row['id'])
            if row.get('accepted_reference_disagreement'):
                ref=references[row['id']]
                error=abs(row['result']['magnification']/ref['value']-1)
                if error>row['target']:raise RuntimeError('actual precision failure: '+row['id'])
                adjudications.append(dict(id=row['id'],target=row['target'],
                    original_reference=row['input']['reference'],independent_reference=ref,
                    magnification=row['result']['magnification'],relative_error=error))
    if total!=14432:raise RuntimeError('wrong full-corpus condition count')
    spec=importlib.util.spec_from_file_location('_lcbinint',native_path)
    native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
    inp=read(BASE/'polar-maturity-20261014/validation.json')['inputs'][29]
    if str(inp['geom_id'])!='1868':raise RuntimeError('legacy input changed')
    legacy_rows=[]
    for target in (1e-3,1e-4,1e-5):
        result=native.binary_adaptive_polar_flux(float(inp['time']),float(inp['y']),
            s=float(inp['s']),q=1/float(inp['q']),rho=float(inp['rho']),
            limb_darkening=native.LimbDarkening(float(inp['c']),0),relative_tolerance=target)
        error=abs(result['magnification']/legacy['value']-1)
        if not result['estimated_target_met'] or error>target or \
           result['error_indicator']>result['requested_error_budget']:
            raise RuntimeError('legacy precision/contract failure')
        legacy_rows.append(dict(target=target,result=result,relative_error=error))
    for name in ('independent-angular-fresh-final-20261015',
                 'independent-angular-extreme-final-20261015'):
        payload=read(BASE/'polar-quadrature-rework'/name/'validation.json')
        check=payload['summary']
        if payload['native_sha256']!=identity['native_sha256']:
            raise RuntimeError('fresh native identity mismatch: '+name)
        if check['false_accepts'] or check['exceptions'] or check['contract_failures'] or \
           check['uncertain_reference_conditions']:
            raise RuntimeError('fresh validation failed: '+name)
        if 'fresh-final' in name and (check['conditions']!=324 or check['accepted']!=324):
            raise RuntimeError('fresh acceptance regression')
        if 'extreme-final' in name:
            rejected=[r for r in payload['rows'] if not r['result']['estimated_target_met']]
            if check['conditions']!=162 or len(rejected)!=1 or \
               rejected[0]['id']!='fresh-15-1.0' or rejected[0]['target']!=1e-5 or \
               rejected[0]['result']['stop_reason']!='map_budget':
                raise RuntimeError('unexpected extreme rejection')
    for filename,count in [('branch-independent.json',798),
                           ('branch-contact-regression.json',288),('branch-prior-small.json',108)]:
        payload=read(BASE/'polar-initial-estimator-20261014'/filename)
        check=payload['summary']
        if payload['native_sha256']!=identity['native_sha256'] or check['conditions']!=count or \
           check['accepted']!=count or check['false_accepts'] or check['exceptions'] or check['contract_failures']:
            raise RuntimeError('prior regression failed: '+filename)
        if filename=='branch-independent.json':
            uncertain=[r for r in payload['rows'] if not r['reference_valid']]
            if len(uncertain)!=3 or any(str(r['id'])!='1868' for r in uncertain):
                raise RuntimeError('unadjudicated legacy reference')
    api=read(BASE/'polar-initial-estimator-20261014/branch-api/api-check.json')
    internal=read(BASE/'polar-independent-ld-green-20261015-v3/expanded-final-contracts.json')
    if api['failures'] or internal['failures']:
        raise RuntimeError('API/internal audit failed')
    if len(api['checks'])!=38 or len(internal['checks'])!=189 or \
       internal['native_sha256']!=identity['native_sha256']:
        raise RuntimeError('internal test scope/identity mismatch')
    report=dict(status='verified',scope='Cartesian-level estimated adaptive-polar internal maturity',
        identity=identity,full_conditions=total,adjudications=adjudications,
        legacy_reference=legacy,legacy_rows=legacy_rows,
        api_checks=len(api['checks']),internal_checks=len(internal['checks']),
        calibrated=False,certified=False,complete_error_model=False,
        mathematical_global_guarantee=False)
    (OUT/'final-audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print('verified',total,'full conditions;',len(api['checks']),'API;',len(internal['checks']),'internal')


if __name__=='__main__':main()
