import json,statistics as S,collections,hashlib,platform
from pathlib import Path
from run import D,R,save
allrows=[];exclusions=[];cases=[]
for f in sorted(D.glob('case-*.json')):
    a=json.loads(f.read_text());cases.append(a['case']);allrows.extend(dict(case=a['case'],**r)for r in a['rows']);exclusions.extend(dict(case=a['case'],**r)for r in a['excluded'])
def valid(r):
    binary=r['case']['kind']=='binary'
    return 'outputs'in r and all(o[2]and(o[9]if binary else o[3])and(k=='0'or o[5 if binary else 4])for k,o in r['outputs'].items())
def pct(values,q):
    values=sorted(values);index=(len(values)-1)*q;lo=int(index);hi=min(lo+1,len(values)-1)
    return values[lo]*(hi-index)+values[hi]*(index-lo)if lo!=hi else values[lo]
groups=[]
for kind in ['binary','triple']:
    for u in [0.,.5]:
        for tol in [1e-3,1e-4]:
            rs=[r for r in allrows if r['case']['kind']==kind and r['limb']==u and r['rtol']==tol and valid(r)]
            if not rs:continue
            ratios=[r['ratios']['1']for r in rs]
            groups.append(dict(kind=kind,limb=u,rtol=tol,n=len(rs),median_value_ms=S.median(r['median_ms']['0']for r in rs),median_gradient_ms=S.median(r['median_ms']['1']for r in rs),median_ratio=S.median(ratios),p90_ratio=pct(ratios,.9),min_ratio=min(ratios),max_ratio=max(ratios),within30percent=sum(v<=1.3 for v in ratios),fejer_over_default_median=S.median(r['median_ms']['2']/r['median_ms']['1']for r in rs)if kind=='triple'else None))
valuechecks=[];missing=[]
for r in allrows:
    if 'outputs'not in r:continue
    vf=D/f"vbm-{r['case']['id']:03d}.json"
    refs=json.loads(vf.read_text())['rows']if vf.exists()else[]
    refs=[q for q in refs if q['limb']==r['limb']and q['rtol']==1e-7 and q['mu']]
    if not refs:missing.append(dict(case_id=r['case']['id'],limb=r['limb'],rtol=r['rtol']));continue
    for mode,out in r['outputs'].items():
        differences={q['method']:abs(out[0]-q['mu'])/abs(q['mu'])for q in refs}
        valuechecks.append(dict(case_id=r['case']['id'],kind=r['case']['kind'],limb=r['limb'],rtol=r['rtol'],mode=mode,differences=differences,passed=max(differences.values())<=r['rtol'],reference_spread=(max(q['mu']for q in refs)-min(q['mu']for q in refs))/min(q['mu']for q in refs)))
fd=[]
for f in sorted(D.glob('fd-[0-9]*.json')):
    a=json.loads(f.read_text());fd.extend(dict(case_id=a['case']['id'],kind=a['case']['kind'],**r)for r in a['rows'])
fdgroups=[]
for kind in ['binary','triple']:
    for mode in ['1','2']:
        rs=[r for r in fd if r['kind']==kind and r['mode']==mode]
        if rs:fdgroups.append(dict(kind=kind,mode=mode,tested=len(rs),resolved=sum(r['resolved']for r in rs),passed=sum(r['passed']for r in rs),failed_resolved=sum(r['resolved']and not r['passed']for r in rs),max_ratio_resolved=max(r['ratio']for r in rs if r['resolved'])))
nodeextras=collections.Counter(int(r['outputs']['1'][4]-r['outputs']['0'][4])for r in allrows if r['case']['kind']=='binary'and'outputs'in r)
bad=[dict(case_id=r['case']['id'],kind=r['case']['kind'],limb=r['limb'],rtol=r['rtol'])for r in allrows if not valid(r)]
summary=dict(host=platform.node(),physical_disks=len(cases),conditions=len(allrows),excluded_conditions=len(exclusions),groups=groups,nonconverged=bad,binary_extra_nodes=dict(nodeextras),value_checks=dict(tested_mode_conditions=len(valuechecks),passed=sum(r['passed']for r in valuechecks),missing_conditions=missing,max_relative_difference=max(max(r['differences'].values())for r in valuechecks)),fd_groups=fdgroups,fd_failures=[r for r in fd if r['resolved']and not r['passed']],vbm_failures={f.name:json.loads(f.read_text())for f in D.glob('vbm-failure-*.json')})
save(D/'summary.json',summary);save(D/'value-checks.json',valuechecks)
summary['value_checks']['per_method']={method:dict(comparisons=sum(method in r['differences']for r in valuechecks),within_requested_difference=sum(r['differences'].get(method,float('inf'))<=r['rtol']for r in valuechecks),max_relative_difference=max(r['differences'][method]for r in valuechecks if method in r['differences']))for method in ['Singlepoly','Multipoly','Nopoly']}
refined=D/'binary-planetary-refined-fd.json'
if refined.exists():
    refined_rows=json.loads(refined.read_text())['rows'];combined=[r for r in fd if r['kind']=='binary'and r['case_id']!=25]+refined_rows
    summary['binary_fd_after_step_refinement']=dict(tested=len(combined),resolved=sum(r['resolved']for r in combined),passed=sum(r['passed']for r in combined),note='Replaces the original case25 reference study only; original unresolved evidence retained. Strict LD value-reference failures for three other binary geometries remain unvalidated.')
summary['isolated_vbm']={f.name:json.loads(f.read_text())for f in D.glob('isolated-vbm-*.json')}
save(D/'summary.json',summary)
paths=[f for f in sorted(D.iterdir())if f.is_file()and f.suffix in ['.py','.cpp','.so','.patch','.md']]
paths += [R/'evidence/triple_fejer_boundary_shape/kernel.cpp',R/'evidence/triple_fejer_boundary_shape/binary-kernel.cpp']
hashes={str(f.relative_to(R)):hashlib.sha256(f.read_bytes()).hexdigest()for f in paths};save(D/'artifact-hashes.json',hashes)
print(json.dumps(summary,indent=2))
