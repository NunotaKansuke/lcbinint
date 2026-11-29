"""Check source reflection and initial meshes against frozen independent references."""
import hashlib,json,math,os,random
from pathlib import Path
from polar_local_adaptive_check import ROOT,load_native
OUT=ROOT/'tests/diagnostics/results/recal2026/polar-geometry-rework'
def main():
    os.sched_setaffinity(0,{0});native=load_native()
    old=ROOT/'tests/diagnostics/results/recal2026/polar-maturity-20261014'
    frozen=json.loads((old/'validation.json').read_text())
    refs={(r['cohort'],str(r['id'])):r for r in frozen['references']}
    for r in json.loads((old/'reference-refinements.json').read_text()):refs[r['cohort'],str(r['id'])]=r
    inputs={(r['cohort'],str(r['geom_id'])):r for r in frozen['inputs']}
    keys=random.Random(202610140504).sample([k for k in inputs if refs[k]['valid']],12)
    rows=[];symmetry=[]
    for key in keys:
        inp=inputs[key];ref=refs[key];reference=ref.get('fine',ref.get('old',{}).get('fine'))
        s,q,rho,x,y,c=[float(inp[k]) for k in ('s','q','rho','time','y','c')]
        for bins in [2,4,8]:
            for ratio in [32.,64.,256.]:
                for goal in [1e-3,1e-4]:
                    pair=[]
                    for sign in [1,-1]:
                        r=dict(id=key[1],cohort=key[0],bins=bins,ratio=ratio,goal=goal,sign=sign,reference=reference)
                        try:
                            result=native.binary_adaptive_polar_flux(x,sign*abs(y),s=s,q=1/q,rho=rho,
                                limb_darkening=native.LimbDarkening(c,0),initial_bins=bins,
                                initial_angular_ratio=ratio,relative_tolerance=goal)
                            error=abs(result['magnification']/reference-1)
                            r.update(result=result,error=error,false_accept=result['estimated_target_met'] and error>goal,
                                contract=not result['estimated_target_met'] or result['error_indicator']<=result['requested_error_budget'])
                            pair.append(result)
                        except Exception as exc:r['exception']=str(exc)
                        rows.append(r)
                    if len(pair)==2 and all(r['estimated_target_met'] for r in pair):
                        difference=abs(pair[0]['magnification']/pair[1]['magnification']-1)
                        symmetry.append(dict(id=key[1],bins=bins,ratio=ratio,goal=goal,difference=difference,passed=difference<1e-9))
    summary=dict(conditions=len(rows),accepted=sum(r.get('result',{}).get('estimated_target_met',False) for r in rows),
        false_accepts=sum(r.get('false_accept',False) for r in rows),exceptions=sum('exception' in r for r in rows),
        contract_failures=sum(not r.get('contract',False) for r in rows),symmetry_pairs=len(symmetry),
        symmetry_failures=sum(not r['passed'] for r in symmetry),
        max_symmetry_difference=max((r['difference'] for r in symmetry),default=0),certified=False)
    payload=dict(summary=summary,inputs=[inputs[k] for k in keys],rows=rows,symmetry=symmetry,
        native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
        reference_sha256=hashlib.sha256((old/'validation.json').read_bytes()).hexdigest(),
        refined_reference_sha256=hashlib.sha256((old/'reference-refinements.json').read_bytes()).hexdigest())
    (OUT/'mesh-validation.json').write_text(json.dumps(payload,indent=2)+'\n');print(json.dumps(summary,indent=2))
    return int(summary['false_accepts'] or summary['exceptions'] or summary['contract_failures'] or summary['symmetry_failures'])
if __name__=='__main__':raise SystemExit(main())
