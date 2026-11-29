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
lines=['# Fixed preparation and limb-darkening breakdown','',
'Scope: current naturally routed twelve-source-disk triple matrix, U/linear LD u=.5, rtol1e-3/1e-4 and atol0. Stage measurements use separate prepared states, alternating U/LD, four untimed and nine timed same-point calls, CPU0. results.json holds all preparation/integration costs and root, sample, quad and refinement counts. These are warm per-source calls, not light-curve throughput.','',
'Observed: the small rho=.075 cases hit the 256-node projected-event cap and then enter a much more expensive 2D complement proof. A diagnostic cap1024 trial needs only 281-439 projected nodes for three affected centers, reducing 2D box counts. The fourth center already finishes projection in 165 nodes. Medium/large cases do not hit the original cap.','',
'Accepted change: raise the projected-event cap from 256 to 512, always bounded by the caller total event budget. Both projected root counts and physical inclusions retain their proofs; the complementary 2D fallback remains. This avoids a premature switch to the more expensive proof without loosening flux tolerance.','',
'Final paired comparison: baseline is the preceding accepted bounded-Horner implementation. Separate prepared states per engine/condition, CPU0, four untimed and eight timed same-point calls, rotating/reversing method order; no compilation during final measurements. VBM direct MultiMag/MultiMagDark with explicit Singlepoly/Multipoly/Nopoly, Tol=0, RelTol=requested, a1=u, a2=0, linear profile.','',
'| source | rtol | before ms | after ms | Singlepoly ms | Multipoly ms | Nopoly ms | paired reduction | wins vs Singlepoly |','|---|---|---|---|---|---|---|---|---|']
for s in checks['summaries']:
    lines.append('| '+('U' if s['limb']==0 else 'LD')+' | '+str(s['rtol'])+' | '+' | '.join(f"{s['median_cpu_ms'][e]:.4f}" for e in engines)+f" | {100*s['paired_reduction']:.1f}% | {s['wins_vs_singlepoly']}/12 |")
lines += ['', 'Times are medians across the twelve point medians. Reduction uses the geometric mean of paired per-point speedups, so it need not equal the ratio of the table medians. VBM uses direct MultiMag/MultiMagDark, explicit method selection, Tol=0, RelTol=requested, a1=u, a2=0 and linear profile. Same-source prepared states are independent. Initial and intermediate trials are retained separately.','',
f"Accuracy differences above requested tolerance or native convergence failures: {len(checks['accuracy_issues'])}. All raw timed samples are retained. References reuse the preceding audit's independent algebraic and three VBM computations at 1e-6/1e-7, plus converged supplemental native references for the two budget-limited cases. Tight algebraic/VBM disagreement reaches 9.12e-6; do not interpret this as a 1e-7 accuracy certificate. Gradient accuracy/overhead is not certified by this value benchmark.",'',
 'Validation: seven related CTest targets pass, including prepared contact support and the existing independent coverage checks. The final paired matrix checks every measured value against all preceding tighter algebraic/VBM references and supplemental converged native references. Requested errors remain unchanged.','',
'Remaining LD work: at rho=.3/rtol1e-4, median preparation costs approximately .24ms for U and LD, while integral costs rise from about1.09ms to3.52ms. LD needs roughly12,759 value samples, with roughly74 promoted samples, and somewhat more radial nodes. Counts alone do not identify the time fraction of promoted arithmetic. Local repair uses a different evaluation/precision policy from the fast regular sample path; sample endpoint uncertainty currently uses the entire circle boundary measure. Localizing error and refinement to the responsible arcs is a code-supported opportunity, not a validated speedup. No LD arithmetic/accuracy policy is changed in this phase. Reducing common preparation can increase the LD/U ratio even when both absolute times improve. No commit or push performed.']
(P/'REPORT.md').write_text('\n'.join(lines)+'\n')
paths=[R/'src/lcbinint/magnification/algebraic_boundary/triple'/n for n in ['projected_radial_events.hpp']]
paths += [R/'tests/triple_algebraic/test_regular.cpp',P/'final.so',R/'evidence/triple_boundary_prediction/combined.so']
provenance=dict(host=platform.node(),platform=platform.platform(),head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),branch=subprocess.check_output(['git','branch','--show-current'],cwd=R,text=True).strip(),source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},protocol='build-final.sh; matched.py final.so final-matched.json; compare.py final.so final-easy.json evidence/triple_contact_common_optimization/easy-input.json; summarize.py. OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1, myenv Python. No compilers active during final timings.')
(P/'provenance.json').write_text(json.dumps(provenance,indent=2))
(P/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in sorted(P.iterdir()) if p.is_file() and p.name!='SHA256SUMS'))
assert len(rows)==48 and not checks['accuracy_issues'] and all(r['pass'] for r in checks['easy']['rows'])
print(json.dumps(checks['summaries'],indent=2))
