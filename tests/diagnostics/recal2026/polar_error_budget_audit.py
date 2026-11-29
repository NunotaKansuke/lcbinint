"""Compare indicated errors with saved-reference differences without censoring failures."""
import argparse
import json
import math
from pathlib import Path


def quantiles(values):
    values = sorted(x for x in values if math.isfinite(x))
    if not values:
        return None
    def at(p):
        index = p * (len(values)-1)
        lo = int(index)
        hi = min(lo+1, len(values)-1)
        return values[lo] + (values[hi]-values[lo]) * (index-lo)
    return dict(median=at(.5), p95=at(.95), p99=at(.99), maximum=values[-1])


def audit(rows, route):
    groups=[]
    for profile in ('uniform','linear'):
        for target in (1e-3,1e-4):
            selected=[r for r in rows if r['profile']==profile and r['target']==target]
            accepted=[r for r in selected if r[route]['converged']=='1']
            def actual(r):
                return r[route+'_error']
            def indicated(r):
                return float(r[route]['indicator'])/abs(float(r[route]['magnification']))
            groups.append(dict(profile=profile,target=target,conditions=len(selected),accepted=len(accepted),
                rejected_ids=[r['id'] for r in selected if r[route]['converged']!='1'],
                actual_over_target=quantiles([actual(r)/target for r in accepted]),
                indicated_over_target=quantiles([indicated(r)/target for r in accepted]),
                indicated_over_actual=quantiles([indicated(r)/max(actual(r),1e-15) for r in accepted]),
                radial_fraction=quantiles([float(r[route]['radial_error'])/max(float(r[route]['indicator']),1e-300) for r in accepted]),
                actual_exceeds_indicated=[dict(id=r['id'],actual=actual(r),indicated=indicated(r)) for r in accepted if actual(r)>indicated(r)],
                actual_exceeds_target=[dict(id=r['id'],actual=actual(r),indicated=indicated(r)) for r in accepted if actual(r)>target]))
    return groups


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args()
    path=args.run/'joined.json'
    rows=json.loads(path.read_text())
    result=dict(input=str(path.resolve()),reference='saved VBM reference; discrepancies are empirical, not exact errors',
        existing_reference_disagreement_ids=['1361','1366','3486'],
        note='All accepted conditions retained; known uncertain or unresolved references are not removed.',
        baseline=audit(rows,'baseline'),candidate=audit(rows,'candidate'),certified=False)
    (args.run/'error-budget-audit.json').write_text(json.dumps(result,indent=2)+'\n')
    for route in ('baseline','candidate'):
        for row in result[route]:
            print(route,row['profile'],row['target'],'actual/target median',row['actual_over_target']['median'],
                  'indicated/actual median',row['indicated_over_actual']['median'],flush=True)


if __name__=='__main__':
    main()
