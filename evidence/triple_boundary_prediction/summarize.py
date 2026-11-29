import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess

P=Path(__file__).resolve().parent;R=P.parent.parent
rows=json.loads((P/'final-matched.json').read_text())['rows']
old=json.loads((R/'evidence/triple_natural_integral_benchmark/results.json').read_text())
supp=json.loads((R/'evidence/triple_natural_integral_benchmark/supplemental-reference.json').read_text())
engines=['before','after','Singlepoly','Multipoly','Nopoly']
checks=dict(conditions=len(rows),accuracy_issues=[],summaries=[],easy=json.loads((P/'final-easy.json').read_text()))
for i,r in enumerate(rows):
    original=next(x for x in old['rows'] if all(x[k]==r[k] for k in ['source','rho','limb','rtol']))
    reference=old['references'][original['reference_id']]['results']
    values=[v[-1]['mu'] for v in reference.values()]
    values += [s['mu'] for s in supp['rows'] if s['reference_id']==original['reference_id']]
    for e in engines:
        for sample in r['samples'][e]:
            diff=max(abs(sample['mu']-v)/abs(v) for v in values)
            if not math.isfinite(sample['mu']) or diff>r['rtol']:
                checks['accuracy_issues'].append(dict(row=i,engine=e,relative_difference=diff))
            if e in ['before','after'] and sample['converged']!=1:
                checks['accuracy_issues'].append(dict(row=i,engine=e,nonconverged=True))
for limb in [0.,.5]:
    for tol in [.001,.0001]:
        subset=[r for r in rows if r['limb']==limb and r['rtol']==tol]
        gm=math.exp(statistics.mean(math.log(r['speedup']) for r in subset))
        summary=dict(limb=limb,rtol=tol,count=len(subset),median_cpu_ms={e:statistics.median(r['median'][e] for r in subset) for e in engines},paired_speedup_geomean=gm,paired_reduction=1-1/gm,wins_vs_singlepoly=sum(r['median']['after']<r['median']['Singlepoly'] for r in subset))
        checks['summaries'].append(summary)
(P/'checks.json').write_text(json.dumps(checks,indent=2))
lines=['# Boundary polynomial evaluation optimization','',
'Scope: same naturally routed triple finite-source matrix as the preceding benchmark: twelve physical source disks, U/linear LD u=.5, rtol1e-3/1e-4 and atol0, 48 conditions, CPU0, separate prepared states. The baseline is the preceding accepted common-contact optimization, not the older natural-routing baseline. Four untimed and eight timed identical-point calls, rotating/reversing engine order. Geometry construction excluded; per-source preparation and integration included. No compiler active during final timings.','',
'Accepted change: one bounded Horner kernel for both radial coefficient evaluation (degree at most eight) and angular sign proof (degree six). It retains the coefficient input uncertainty, a forward rounding-error bound and underflow padding, rather than reconstructing an error ball after each scalar operation. Unresolved signs still use existing physical interval and local quad fallbacks. Requested tolerance, refinement controller, point/hex routing, source-disk dispatch and derivative formulas are unchanged.','',
'For exact coordinate x and coefficient balls, let M=sum(abs(a_i)*abs(x)^i) and E=sum(error_i*abs(x)^i). The centre Horner error is bounded by gamma_(2n)*M. The implemented (2n+4)*epsilon bound and 1+256*epsilon inflation cover the centre error and rounding in the positive M/E recurrences for n<=8 at the supported scalar precisions. See point_polynomial.hpp and the promoted-interval tests.','',
'| source | rtol | before ms | after ms | Singlepoly ms | Multipoly ms | Nopoly ms | paired reduction | wins vs Singlepoly |','|---|---|---|---|---|---|---|---|---|']
for s in checks['summaries']:
    lines.append('| '+('U' if s['limb']==0 else 'LD')+' | '+str(s['rtol'])+' | '+' | '.join(f"{s['median_cpu_ms'][e]:.4f}" for e in engines)+f" | {100*s['paired_reduction']:.1f}% | {s['wins_vs_singlepoly']}/12 |")
lines += ['', 'Times are medians across the twelve point medians. Reduction uses the geometric mean of paired per-point speedups, so it need not equal the ratio of the table medians. VBM uses direct MultiMag/MultiMagDark, explicit method selection, Tol=0, RelTol=requested, a1=u, a2=0 and linear profile. Same-source prepared states are independent. Initial and intermediate trials are retained separately.','',
f"Accuracy differences above requested tolerance or native convergence failures: {len(checks['accuracy_issues'])}. All raw timed samples are retained. References reuse the preceding audit's independent algebraic and three VBM computations at 1e-6/1e-7, plus converged supplemental native references for the two budget-limited cases. Tight algebraic/VBM disagreement reaches 9.12e-6; do not interpret this as a 1e-7 accuracy certificate. Gradient accuracy/overhead is not certified by this value benchmark.",'',
'Validation: seven relevant targets rebuilt and passed: point signs, angular topology, events, integral, exact resultant coefficients, prepared support and smooth gradients. The point-sign test adds 2,000 random uncertain polynomials at each of binary64 and hardware extended precision, compared against promoted interval Horner evaluation, in addition to existing physical near-root sign checks. Final easy-case observations and hashes are retained. This benchmark does not certify gradient accuracy or marginal gradient overhead.','',
'Rejected trials are retained: two-radius Newton prediction; polynomial Newton proposals; source-basis dot products; binomial lookup; a whole-unit-circle sign bound; coarse primal endpoint budgets, including a tighter-centre and conservative-budget variant; and two alternative lens origins. Their pilots did not improve the complete matrix enough to adopt them. Several early trial runs may overlap compilation and are diagnostic only; final-matched.json is the performance evidence. Remaining: uniform rtol1e-3 still trails Singlepoly; global event completeness remains substantial work. No commit or push performed.']
(P/'REPORT.md').write_text('\n'.join(lines)+'\n')
paths=[R/'src/lcbinint/magnification/algebraic_boundary/triple'/n for n in ['point_polynomial.hpp']]
paths += [R/'tests/triple_algebraic/test_point_sign.cpp',P/'combined.so',R/'evidence/triple_contact_common_optimization/final.so']
provenance=dict(host=platform.node(),platform=platform.platform(),head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),branch=subprocess.check_output(['git','branch','--show-current'],cwd=R,text=True).strip(),source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},protocol='build-combined.sh; matched.py combined.so final-matched.json; compare.py combined.so final-easy.json evidence/triple_contact_common_optimization/easy-input.json; summarize.py. OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1, myenv Python. No compilers active during final timings.')
(P/'provenance.json').write_text(json.dumps(provenance,indent=2))
(P/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in sorted(P.iterdir()) if p.is_file() and p.name!='SHA256SUMS'))
assert len(rows)==48 and not checks['accuracy_issues'] and all(r['pass'] for r in checks['easy']['rows'])
print(json.dumps(checks['summaries'],indent=2))
