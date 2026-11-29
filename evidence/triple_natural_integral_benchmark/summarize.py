import hashlib
import json
import math
from pathlib import Path
import statistics

P = Path(__file__).resolve().parent
d = json.loads((P/'results.json').read_text())
engines = ['algebraic', 'Singlepoly', 'Multipoly', 'Nopoly', 'floodfill']
checks = dict(conditions=len(d['rows']), excluded=len(d['excluded']), methods=sorted(set(r['route']['method'] for r in d['rows'])), reference_issues=[], nonconverged=[], accuracy_issues=[], summaries=[])
supplemental = json.loads((P/'supplemental-reference.json').read_text())
checks['supplemental_references'] = supplemental
for item in supplemental['rows']:
    for row in d['rows']:
        if row['reference_id'] == item['reference_id']:
            for engine, summary in row['summary'].items():
                summary['relative_differences_to_tight']['supplemental_algebraic'] = abs(summary['mu']-item['mu'])/abs(item['mu'])
for i, ref in enumerate(d['references']):
    tight = [v[-1]['mu'] for v in ref['results'].values()]
    spread = (max(tight)-min(tight))/abs(tight[0]) if all(x is not None for x in tight) else math.inf
    changes = {k: None if any(x['mu'] is None for x in v) else abs(v[1]['mu']-v[0]['mu'])/abs(v[1]['mu']) for k,v in ref['results'].items()}
    native_ok = all(x['converged']==1 for x in ref['results']['algebraic'])
    ref['tight_relative_spread'] = spread
    ref['relative_refinement_changes'] = changes
    if spread > 1e-6 or not native_ok or any(x is None or x>1e-6 for x in changes.values()):
        checks['reference_issues'].append(dict(id=i, spread=spread, changes=changes, native_converged=native_ok))
for i,r in enumerate(d['rows']):
    for e,s in r['summary'].items():
        if e in ['algebraic','floodfill'] and any(x['converged']!=1 for x in r['samples'][e]):
            checks['nonconverged'].append(dict(row=i,engine=e))
        max_diff = max(v for v in s['relative_differences_to_tight'].values() if v is not None)
        s['max_relative_difference'] = max_diff
        if s['nonfinite'] or max_diff>r['rtol']:
            checks['accuracy_issues'].append(dict(row=i, engine=e, max_relative_difference=max_diff))
for tol in [.001,.0001]:
    for limb in [0.,.5]:
        rows = [r for r in d['rows'] if r['rtol']==tol and r['limb']==limb]
        summary = dict(rtol=tol, limb=limb, count=len(rows), median_ms={e:statistics.median(r['summary'][e]['median_cpu_ms'] for r in rows) for e in engines}, algebraic_speedup_geomean={e:math.exp(statistics.mean(math.log(r['summary'][e]['median_cpu_ms']/r['summary']['algebraic']['median_cpu_ms']) for r in rows)) for e in engines[1:]}, algebraic_wins={e:sum(r['summary']['algebraic']['median_cpu_ms']<r['summary'][e]['median_cpu_ms'] for r in rows) for e in engines[1:]}, max_relative_difference={e:max(r['summary'][e]['max_relative_difference'] for r in rows) for e in engines}, annuli={e:sorted(set(x for r in rows for x in r['summary'][e]['annuli'] if x is not None)) for e in engines})
        checks['summaries'].append(summary)
(P/'checks.json').write_text(json.dumps(checks,indent=2))
(P/'results.json').write_text(json.dumps(d,indent=2,allow_nan=False))
lines=['# Naturally routed triple finite-source integration benchmark','',d['protocol'],'','## Aggregate CPU times','','Each cell is the median across the twelve physical source disks of the per-disk median CPU time. These are repeated-point warm timings, not light-curve throughput. One lens geometry only. No production solver changes.','','| rtol | LD u | algebraic ms | Singlepoly ms | Multipoly ms | Nopoly ms | floodfill ms |','|---|---|---|---|---|---|---|']
for s in checks['summaries']:
    lines.append('| '+str(s['rtol'])+' | '+str(s['limb'])+' | '+' | '.join(f"{s['median_ms'][e]:.4f}" for e in engines)+' |')
lines += ['', '## Accuracy and route checks','',f"Completed {len(d['rows'])} conditions, {len(d['excluded'])} exclusions. Normal router methods: {checks['methods']} (2 = Cartesian image-plane inverse ray).",'',f"Reference issues: {len(checks['reference_issues'])}; nonconverged native conditions at requested tolerances: {len(checks['nonconverged'])}; engine-condition differences above requested tolerance: {len(checks['accuracy_issues'])}.",'','References are independently recomputed with algebraic and all three VBM methods at rtol 1e-6 and 1e-7, absolute tolerance zero. Two native tight reference cases did not converge with the default refinement budget; both converged in the supplemental existing reference harness at rtol1e-9/atol1e-10, refined event centers and maximum_refinements512. The original failed attempts remain in the raw results. All measured values also pass the requested relative difference against these supplemental references. Tight algebraic versus VBM differences reach 9.12e-6, so the reference matrix is not certified at 1e-7. Mutual agreement and tightening stability are diagnostics, not proof of truth. All exceptions and disagreements are retained in checks.json. Floodfill reports its native convergence flag; VBM exposes no equivalent convergence flag in this harness.','','Floodfill times include the center point-source call and normal routing; direct algebraic and VBM times include their per-source integration/support work but omit public dispatch and geometry construction. The different routing prefix prevents interpreting this as a perfectly isolated floodfill-kernel ratio. All five methods use separate prepared states. No gradient precision or overhead claim is made.','','## Per-condition results','','| source | rho | u | rtol | algebraic ms | Singlepoly ms | Multipoly ms | Nopoly ms | floodfill ms |','|---|---|---|---|---|---|---|---|---|']
for r in d['rows']:
    lines.append('| '+str(r['source'])+' | '+str(r['rho'])+' | '+str(r['limb'])+' | '+str(r['rtol'])+' | '+' | '.join(f"{r['summary'][e]['median_cpu_ms']:.4f}" for e in engines)+' |')
(P/'REPORT.md').write_text('\n'.join(lines)+'\n')
(P/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in sorted(P.iterdir()) if p.is_file() and p.name!='SHA256SUMS'))
print(json.dumps(checks,indent=2))
