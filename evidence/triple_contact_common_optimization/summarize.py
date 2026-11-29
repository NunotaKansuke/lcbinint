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
lines=['# Shared contact-integration optimization','',
'Scope: naturally routed finite-source triple integrals. No point/hex routing changes. Relative tolerance 1e-3/1e-4, absolute tolerance zero, U and linear LD u=.5. One lens geometry, twelve source disks, 48 conditions; the preceding route audit confirmed all select Cartesian finite-source integration. CPU0, separate prepared state per engine/condition, rotating/reversing order, four untimed calls and eight timed identical-point repeats. Geometry construction excluded; source support and integration included. This is not light-curve throughput.','',
'Changes: (1) For integrations whose support required resultant event isolation, amortize the certified point-sign polynomial after eight continued radii instead of 64. Retain 64 on smooth component support: an unconditional early-build trial regressed smooth uniform timings and was rejected. Signs still carry error balls and ambiguous cases retain the physical interval/quad fallback. (2) Accumulate each resultant polynomial-convolution coefficient as a short dot product, with a combined bound on input uncertainty, centre rounding and underflow. This removes per-operation ball-radius inflation without changing the requested tolerance or event inclusion criteria.','',
'The uninstrumented paired benchmark is the performance evidence. The separate gprof diagnostic uses a moving source around the contact fixture and identifies resultant coefficient formation and boundary continuation as substantial costs; its percentages are instrumented samples, not precise native stage fractions.','',
'| source | rtol | before ms | after ms | Singlepoly ms | Multipoly ms | Nopoly ms | paired reduction | wins vs Singlepoly |','|---|---|---|---|---|---|---|---|---|']
for s in checks['summaries']:
    lines.append('| '+('U' if s['limb']==0 else 'LD')+' | '+str(s['rtol'])+' | '+' | '.join(f"{s['median_cpu_ms'][e]:.4f}" for e in engines)+f" | {100*s['paired_reduction']:.1f}% | {s['wins_vs_singlepoly']}/12 |")
lines += ['', 'Times are medians across the twelve point medians. Reduction uses the geometric mean of paired per-point speedups, so it need not equal the ratio of the table medians. VBM uses direct MultiMag/MultiMagDark, explicit method selection, Tol=0, RelTol=requested, a1=u, a2=0 and linear profile. Same-source prepared states are independent. Initial and intermediate trials are retained separately.','',
f"Accuracy differences above requested tolerance or native convergence failures: {len(checks['accuracy_issues'])}. All raw timed samples are retained. References reuse the preceding audit's independent algebraic and three VBM computations at 1e-6/1e-7, plus converged supplemental native references for the two budget-limited cases. Tight algebraic/VBM disagreement reaches 9.12e-6; do not interpret this as a 1e-7 accuracy certificate. Gradient accuracy/overhead is not certified by this value benchmark.",'',
'Validation: related resultant, event, angular topology, integral, prepared-support and smooth-gradient tests are rebuilt and run; the resultant test includes exact rational reference coefficients and 2,000 random convolution cases with binary128 endpoint checks. See tests-final.log. Final easy-case regressions and all source hashes are retained in checks.json/provenance.json.','',
'Remaining: uniform rtol1e-3 still trails Singlepoly. Other lens geometries, finer contact/cusp sweeps and gradient-cost optimization remain outside this bounded performance claim. No commit or push performed.']
(P/'REPORT.md').write_text('\n'.join(lines)+'\n')
paths=[R/'src/lcbinint/magnification/algebraic_boundary/triple'/n for n in ['angular_topology.hpp','support_resultant.hpp','integrator.hpp']]
paths += [R/'tests/triple_algebraic/test_resultant.cpp',P/'final.so',R/'evidence/triple_natural_integral_benchmark/kernel.so']
provenance=dict(host=platform.node(),platform=platform.platform(),head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),branch=subprocess.check_output(['git','branch','--show-current'],cwd=R,text=True).strip(),source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},protocol='build-final.sh; matched.py final.so final-matched.json; compare.py final.so final-easy.json evidence/triple_contact_common_optimization/easy-input.json; summarize.py. OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1, myenv Python. No compilers active during final timings.')
(P/'provenance.json').write_text(json.dumps(provenance,indent=2))
(P/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in sorted(P.iterdir()) if p.is_file() and p.name!='SHA256SUMS'))
assert len(rows)==48 and not checks['accuracy_issues'] and all(r['pass'] for r in checks['easy']['rows'])
print(json.dumps(checks['summaries'],indent=2))
