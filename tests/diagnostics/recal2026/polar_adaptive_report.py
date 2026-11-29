"""Summarize the saved paired polar experiment without dropping failures."""
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'tests/diagnostics/results/recal2026/polar-local-adaptive-20261014'

def geomean(values):
    return math.exp(statistics.mean(math.log(v) for v in values)) if values else None

def main():
    rows=[]
    inputs=[]
    for name,metadata,cohort in [
        ('paired-development.tsv','polar-cartesian-start-grid-20261014/selected.json','development'),
        ('paired-fresh.tsv','initial8-repair-cost-20261014/fresh.json','fresh')]:
        refs=json.loads((OUT.parent/metadata).read_text())
        for r in refs:r['cohort']=cohort
        inputs.extend(refs)
        lookup={r['geom_id']:r for r in refs}
        for r in csv.DictReader((OUT/name).open(),delimiter='\t'):
            ref=lookup[r['sample_id']]
            for key in ['target','magnification','ms','indicator','angular_error','radial_error']:
                r[key]=float(r[key])
            r['met']=r['met']=='1'
            r.update(cohort=cohort,profile=ref['profile'],reference=float(ref['reference']))
            r['relative_error']=abs(r['magnification']/r['reference']-1)
            r['accurate']=math.isfinite(r['relative_error']) and r['relative_error']<=r['target']
            r['valid']=r['accurate'] and (r['met'] or r['method'] in ['polar32','polar64'])
            rows.append(r)
    index={(r['cohort'],r['sample_id'],r['target'],r['method']):r for r in rows}
    polar=[r for r in rows if r['method']=='polar_adaptive']
    comparisons=[]
    for cohort in ['development','fresh','high']:
        for profile in ['uniform','linear']:
            for target in [1e-3,1e-4]:
                selected=[r for r in polar if r['profile']==profile and r['target']==target and
                    (r['reference']>=300 and r['cohort']=='development' if cohort=='high' else r['cohort']==cohort)]
                comparison=dict(cohort=cohort,profile=profile,target=target,inputs=len(selected),
                    accurate_accepted=sum(r['valid'] for r in selected), comparisons={})
                for method in ['cartesian8','cartesian16','polar32','polar64']:
                    pairs=[(r,index[r['cohort'],r['sample_id'],target,method]) for r in selected
                        if r['valid'] and index[r['cohort'],r['sample_id'],target,method]['valid']]
                    comparison['comparisons'][method]=dict(count=len(pairs),speedup=geomean([b['ms']/a['ms'] for a,b in pairs]))
                comparisons.append(comparison)
    api=json.loads((OUT/'api-comparison.json').read_text())
    public=[]
    public_index={(r['sample_id'],r['target'],r['method']):r for r in api['rows']}
    for target in [1e-3,1e-4]:
        selected=[r for r in api['rows'] if r['method']=='polar_adaptive' and r['target']==target]
        comparison=dict(target=target,inputs=len(selected),median_polar_ms=statistics.median(r['ms'] for r in selected),comparisons={})
        for method in ['cartesian8','cartesian16','vbm']:
            pairs=[(r,public_index[r['sample_id'],target,method]) for r in selected if r.get('accurate') and r.get('met') and
                public_index[r['sample_id'],target,method].get('accurate') and public_index[r['sample_id'],target,method].get('met')!=False]
            comparison['comparisons'][method]=dict(count=len(pairs),speedup=geomean([b['ms']/a['ms'] for a,b in pairs]))
        public.append(comparison)
    api_checks=json.loads((OUT/'api-check.json').read_text())
    summary=dict(inputs=len(inputs),conditions=len(polar),accepted=sum(r['met'] for r in polar),
        false_accepts=sum(r['met'] and not r['accurate'] for r in polar),
        unaccepted=[r for r in polar if not r['met']],comparisons=comparisons,public_api=public,
        api_checks=api_checks['failures'],api_check_count=len(api_checks['checks']),
        certified=False,complete_error_model=False)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (OUT/'annotated-results.json').write_text(json.dumps(rows,indent=2)+'\n')
    (OUT/'inputs.json').write_text(json.dumps(inputs,indent=2)+'\n')
    def table(cohort):
        lines=['|profile|target|accepted / inputs|Cartesian8 / polar|pairs|Cartesian16 / polar|pairs|fixed polar64 / polar|pairs|',
               '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for c in comparisons:
            if c['cohort']!=cohort:continue
            def fields(method):
                d=c['comparisons'][method]
                return f"{d['speedup']:.2f}" if d['speedup'] is not None else 'n/a',str(d['count'])
            lines.append('|'+ '|'.join([c['profile'],str(c['target']),f"{c['accurate_accepted']} / {c['inputs']}",*fields('cartesian8'),*fields('cartesian16'),*fields('polar64')])+'|')
        return '\n'.join(lines)
    public_lines=['|target|polar median ms|Cartesian8 / polar|pairs|Cartesian16 / polar|pairs|VBM / polar|pairs|',
                  '|---|---:|---:|---:|---:|---:|---:|---:|']
    for c in public:
        fields=[str(c['target']),f"{c['median_polar_ms']:.3f}"]
        for method in ['cartesian8','cartesian16','vbm']:
            d=c['comparisons'][method];fields.extend([f"{d['speedup']:.2f}",str(d['count'])])
        public_lines.append('|'+ '|'.join(fields)+'|')
    failed='\n'.join(f"- {r['cohort']} ID{r['sample_id']}, target={r['target']}: {r['stop_reason']}; actual relative error={r['relative_error']:.6g}" for r in summary['unaccepted'])
    report=f'''# Polar retained local adaptation — 2026-10-14

106 profile-specific inputs, 212 target conditions (Uniform/linear LD, 1e-3/1e-4). Estimated acceptance: **{summary['accepted']} / {summary['conditions']}**; false accepts against the saved VBM RelTol1e-6 references: **{summary['false_accepts']}**. Remaining conditions are listed below. These finite, selected matrices do not establish a general guarantee. `certified=false`, `complete_error_model=false`.

## Final implementation

- New explicit `binary_adaptive_polar_flux` API. Initial radial bins=4; independent coarse angular panel ratio=64. Discovery uses the existing ratio4 flood fill, then groups angular intervals; the ratio64 value does not weaken flood-fill connectivity.
- For each sampled angle, form the real source-limb sextic from the binary rational lens equation. Its derivative isolates radial branches in long double, using stable quadratic roots and safeguarded Newton with brackets. Physical lens residuals finish the limb roots. No extra complex source-image quintic solves are added by this integration controller.
- Boundary treatment integrates to those solved physical limb roots; the root-location uncertainty enters the radial error indicator. Uniform flux uses the exact annular r dr primitive. This explicit route does not add a separate Bennett Eq. (15) stencil because it locates and integrates the moving boundary directly.
- Uniform radial flux uses the exact r dr primitive between corrected limb roots. Linear LD uses r=a+(b-a)sin²(theta), nested radial Simpson panels and retained nodes. Thus a dark limb does not zero the geometric boundary-location indicator.
- Angular Simpson panels retain evaluated radial integrals in a cyclic dyadic-key cache. Split only the largest indicated angular interval; each split adds new angular columns. Retain the completed radial columns and radial quadrature values. Include an error floor at radial split/merge and angular caps, and seed guards based on the inverse Jacobian ellipse. Follow nonempty angular endpoints until the support closes.
- The indicators are deliberately empirical: angular 64*abs(Simpson defect), radial 8*abs(defect), plus root-location terms. The returned total is the sum of angular and radial indicators for supported finite results. These are estimates, not mathematical enclosures.
- One-call map budget=1,000,000; angular depth=12, radial depth=10. Stop reports distinguish acceptance, map budget, resolution limits and unresolved seed support. C++ `FiniteSourceResult` acceptance/error fields use the same controller. No global polar coarse/fine rerun wraps the new controller.
- Existing default routing, Cartesian initial16, fixed polar ratio4, and manuscript body are unchanged. Each call starts fresh adaptive state; previous-epoch geometry persistence is not the source of the measured improvement.

## Matched native kernel measurements

CPU0, one thread, warmup excluded, rotated method order, median of3. Includes seed retrieval/support checks, coarse discovery, lens maps, branch isolation, boundary corrections, Uniform/LD integration, error aggregation and local refinements. Excludes centre-image solves and caustic/index construction. All methods use the same inputs and build. Every speed ratio below includes only pairs that actually meet the target and, for adaptive methods, report acceptance. Fixed-grid polar has no runtime target acceptance contract; it is included only after reference accuracy succeeds. Rejected and false-accepted comparators remain in raw results.

### High magnification (A_ref >= 300), selected 12 inputs

{table('high')}

### Development / prior holdout, all 60 inputs

{table('development')}

### Fresh lens configurations, 46 inputs

{table('fresh')}

The high-A speedups are conditional on this small matrix. At low/moderate A, the sextic branch work can cost more than Cartesian. No unconditional coordinate switch is implemented.

## Public Python APIs and VBM

12 high-A inputs, both profiles and targets, 96 result rows. Public LC calls include fresh LensModel/source-image/support preparation plus the adaptive calculation; VBM finite-source call includes its own image/contour work, with object creation excluded. All timings include Python-call overhead, use CPU0/one thread, rotated order and median of3. VBM {api['vbm_version']}, Tol=1e-12, RelTol=target, `a1=c`, BinaryMag for Uniform and BinaryMagDark for LD. Native LC convention uses (time,y), q_native=1/q; VBM physical source=(-time,y). The API comparison avoids claiming a kernel-only speedup as an end-to-end one.

{chr(10).join(public_lines)}

A ratio <1 means the comparator is faster. VBM remains faster across this high-A set in the geometric mean; this implementation does not claim overall superiority to VBM.

## Independent checks and regressions

- {summary['api_check_count']} API/physics checks, failures={summary['api_checks']}: independent single-lens source-plane quadrature for rho=.01/.1, c=0/.5/1 and both targets; reflection across the angular wrap; invalid arguments; budget exception recovery; angular/radial limits; absolute/relative target and false-certification contracts.
- The near-coincident binary single-lens limit has actual relative errors below 5e-8, but its existing binary seed certificate is unresolved. The API keeps acceptance false and indicator infinite. Numerical agreement is not treated as a support proof.
- 240 saved fixed polar32/64 comparisons remain bit-identical to the previous implementation. Explicit adaptive mode alone changes behavior.
- The native paired runner checks that its finite result's error, acceptance and refinement depth agree with the controller, including unaccepted results.

## Remaining unaccepted conditions

{failed}

## Attempts not adopted

The original coarse radial-window tracking prototype was fast but missed overlapping radial branches and shifted angular tips; its error estimate could be small despite large actual error. Its artifacts and audit remain local (`scanning-prototype.inc`, all-*.tsv, problem-radial-audit.json). It is not the shipping candidate. Real sextic branch isolation replaced that path. Pure recursive bisection was correct on the selected matrix but slower; stable quadratic formulas and bracketed Newton preserved the checked accuracy and reduced the cost.

## Reproduce and provenance

`cmake --build build-adaptive-production -j2`; compile `tests/diagnostics/recal2026/polar_adaptive_comparison_runner.cpp` using `provenance.json`'s command. Run the paired runner with saved input TSVs as its two arguments (input/output), under `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 0`. Run `polar_local_adaptive_check.py`, `polar_adaptive_api_comparison.py`, then `polar_adaptive_report.py` with the recorded Python environment. Build/import paths are explicit; the editable installed extension is not used. No binaries, builds or large traces need to be committed.

`provenance.json`, `inputs.json`, paired TSVs, annotated-results.json, api-comparison.json and api-check.json retain inputs, commands, source identities, every failed condition and measurement boundaries. Current source changes are uncommitted on feature/boundary-error-and-discriminant-support, based on 285ce8e4. master is not merged.
'''
    (OUT/'REPORT.md').write_text(report)
    files=[ROOT/'src/lcbinint/magnification'/n for n in ['adaptive_polar_impl.inc','finite_source_magnifier.cpp','probe_diagnostics.cpp','probe_diagnostics.hpp']]
    files.extend(ROOT/n for n in ['python/bind_lc.cpp','tests/diagnostics/recal2026/polar_adaptive_comparison_runner.cpp','tests/diagnostics/recal2026/polar_local_adaptive_check.py','tests/diagnostics/recal2026/polar_adaptive_api_comparison.py','tests/diagnostics/recal2026/polar_adaptive_report.py'])
    def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
    gsl='/home/nunota/.miniconda3/envs/myenv/lib'
    compile_command=['c++','-O3','-DNDEBUG','-std=gnu++17','-fopenmp','-Iinclude','-Isrc','tests/diagnostics/recal2026/polar_adaptive_comparison_runner.cpp','-o',str(OUT/'paired-runner'),'-Wl,--start-group','build-adaptive-production/liblcbinint_lightcurve.a','build-adaptive-production/liblcbinint_magnification.a','-Wl,--end-group','-Wl,-rpath,'+gsl,gsl+'/libgsl.so',gsl+'/libgslcblas.so','-lm']
    provenance=dict(timestamp=datetime.now(timezone.utc).isoformat(),host=platform.node(),root=str(ROOT),
        head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip(),
        dirty_source_files={str(p.relative_to(ROOT)):digest(p) for p in files},
        artifacts={p.name:digest(p) for p in [OUT/'paired-development.tsv',OUT/'paired-fresh.tsv',OUT/'api-check.json',OUT/'api-comparison.json',OUT/'inputs.json',OUT/'paired-runner']},
        input_files={str(p.relative_to(ROOT)):digest(p) for p in [OUT.parent/'polar-cartesian-start-grid-20261014/input.tsv',OUT.parent/'polar-cartesian-start-grid-20261014/selected.json',OUT.parent/'initial8-repair-cost-20261014/fresh-input.tsv',OUT.parent/'initial8-repair-cost-20261014/fresh.json']},
        compile_command=compile_command,build_command=['cmake','--build','build-adaptive-production','-j2'],
        python='/home/nunota/.miniconda3/envs/myenv/bin/python',cpu_affinity=[0],threads=1,repeats=3,
        run_commands=[dict(command=[str(OUT/'paired-runner'),str(source),str(destination)],
            environment=dict(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),affinity=[0]) for source,destination in [
            (OUT.parent/'polar-cartesian-start-grid-20261014/input.tsv',OUT/'paired-development.tsv'),
            (OUT.parent/'initial8-repair-cost-20261014/fresh-input.tsv',OUT/'paired-fresh.tsv')]],
        timing_native='preplanned centre seeds and caustic/index construction excluded; all integration/support/error/refinement work included; rotated method order',
        timing_public=api['timing'],configuration=dict(initial_bins=4,initial_angular_ratio=64,max_angular_depth=12,max_radial_depth=10,max_lattice_maps=1000000),
        reference='saved independent VBM RelTol1e-6; numerical accuracy reference, not an interval certificate',certified=False,complete_error_model=False)
    (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print('conditions',summary['conditions'],'accepted',summary['accepted'],'false accepts',summary['false_accepts'],'api failures',summary['api_checks'])

if __name__=='__main__':main()
