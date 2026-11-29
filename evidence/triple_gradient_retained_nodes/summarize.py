from pathlib import Path
import json,statistics as S,hashlib,subprocess,shutil,difflib
P=Path(__file__).resolve().parent;R=P.parent.parent;old=P.parent/'triple_gradient_shape_replay'
rows=json.loads((P/'carried-anchor.json').read_text())['rows'];assert len(rows)==86 and all(r['valid']for r in rows)
for name in ['holdout-release.json','holdout-extremes-release.json']:
 original=json.loads((old/name).read_text())['rows'];current=[r for r in rows if r['reference_file']==name]
 assert len(original)==len(current)
 assert all(a['after']['output'][0]==b['output'][0]for a,b in zip(original,current))
fd=json.loads((P/'independent-fd.json').read_text());physical=json.loads((P/'physical.json').read_text());assert physical['status']=='PASS'
bench=[json.loads((P/f'isolated-final-{i}.json').read_text())for i in [1,2,3]];summary=[]
for i,r in enumerate(bench[0]['rows']):
 samples=[b['rows'][i]for b in bench];reduction=[100*(1-1/s['gradient_speedup'])for s in samples]
 summary.append(dict(case=r['case'],limb=r['limb'],rtol=r['rtol'],median_cpu_ms={k:S.median(s['median_cpu_ms'][k]for s in samples)for k in r['median_cpu_ms']},reduction_percent=S.median(reduction),reduction_percent_range=[min(reduction),max(reduction)],added_percent=S.median(s['added_percent']for s in samples),parameter_jets=r['output']['after_gradient'][6],quad_samples=r['output']['after_gradient'][7]))
result=dict(status='validated_improvement_goal_not_met',goal_maximum_added_percent=30,gradient_reference_conditions=len(rows),gradient_reference_components=8*len(rows),gradient_maximum_budget_ratio=max(r['ratio']for r in rows),independent_fd_components=len(fd['rows']),independent_fd_pairs=sum(len(r['steps'])for r in fd['rows']),physical_components=len(physical['rows']),primal_values_unchanged_conditions=len(rows),ctest='22/22 PASS',benchmark=summary)
(P/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
source=list((R/'src/lcbinint/magnification/algebraic_boundary/triple').glob('*.hpp'))+[R/'tests/triple_algebraic/test_gradient_replay.cpp',R/'python/bind_triple_algebraic.cpp',R/'python/bind_lc.cpp']
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
prov=dict(cwd=str(R),branch=subprocess.check_output(['git','branch','--show-current'],cwd=R,text=True).strip(),head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),host=subprocess.check_output(['hostname'],text=True).strip(),compiler=subprocess.check_output(['c++','--version'],text=True).splitlines()[0],source_sha256={str(f.relative_to(R)):sha(f)for f in source},native_sha256={str(f.relative_to(R)):sha(f)for f in (R/'build-triple-native').glob('_lcbinint*.so')},sources_unchanged_during_final_build=True,compile_command='TMPDIR=$PWD/evidence/triple_gradient_retained_nodes/compiler-tmp c++ -O3 -DNDEBUG -std=c++17 -fPIC -shared -fno-fast-math -ffp-contract=off -Isrc evidence/triple_gradient_shape_replay/kernel.cpp build-triple-native/CMakeFiles/lcbinint_lightcurve.dir/src/lcbinint/model/triple_lens_geometry.cpp.o build-triple-native/liblcbinint_magnification.a -o evidence/triple_gradient_retained_nodes/carried-anchor.so -lquadmath',benchmark='CPU 0; thread_time_ns; per-route PreparedRegularSupport; 4 warm + 24 rotated/reversed calls; 3 repetitions; frequency uncontrolled; new ELF namespace per library using dlmopen')
(P/'provenance.json').write_text(json.dumps(prov,indent=2)+'\n')
(P/'git-status.txt').write_text(subprocess.check_output(['git','status','--short'],cwd=R,text=True))
(P/'accepted-source').mkdir(exist_ok=True)
for f in source:
 if f.name in ['gradient_replay.hpp','gradient_angular_chart.hpp','gradient_quadrature.hpp','test_gradient_replay.cpp']:shutil.copyfile(f,P/'accepted-source'/f.name)
a=(P/'before-gradient_replay.hpp').read_text().splitlines(True);b=(R/'src/lcbinint/magnification/algebraic_boundary/triple/gradient_replay.hpp').read_text().splitlines(True)
(P/'gradient-replay-change.diff').write_text(''.join(difflib.unified_diff(a,b,fromfile='before/gradient_replay.hpp',tofile='after/gradient_replay.hpp')))
text='''# Triple gradient: retained work and chart cost

The added-cost target of 30% is **not met**. This phase lowers gradient-call time without changing the value tolerance or adding derivative-error refinement. Default gradients remain finite/usable, not individually error-certified.

## Accepted implementation

- Carry each successful angular endpoint and its radial velocity into the next radial sample, when nearer than the retained primal seed. Match arcs modulo 2pi; retain orientation, membership and overlap guards. Failed samples do not advance this anchor. Existing local topology/quad repairs remain.
- Bound whole-arc concavity using minimum pole distances and bounds on g', g''. If phi is strictly concave there is no positive interior minimum, so omit the 32-sample complex-minimum search. The regression independently checks curvature at 33 locations on qualifying random arcs.
- Use 24 rather than 32 Gaussian nodes at the common radial replay level; retain higher orders at higher primal levels. Add independent quadrature moment checks through degree 47.
- In the LD hyperbolic chart use 12 nodes in interior cells, retaining 16 at physical square-root ends. Uniform angular reductions failed and were rejected.
- Ordinary value code is unchanged; all 86 traced primal magnifications are bitwise identical to the previous accepted implementation. No useful value-only code change was established in this phase.

## Matched point-integrator timing

Same two caustic-contact/large disks as the prior phase, masses [.72,.20,.08], lenses [0,1,-.4+.6i], U/linear LD=.5, atol=0 and rtol=1e-3/1e-4. Each library owns its PreparedRegularSupport. CPU 0, thread CPU time, 4 warm + 24 rotated/reversed timed calls, three repetitions; clock frequency is uncontrolled. Preparation and integration are both timed; builds, I/O and Python imports are excluded. Every gradient call is checked against saved converged physical finite differences. Reductions below are medians of the three paired ratios; absolute times are separately the medians of three run medians, so their ratios need not exactly match.

| case | limb | rtol | value ms | old gradient ms | new gradient ms | gradient time reduction | new added cost |
|---|---:|---:|---:|---:|---:|---:|---:|
'''
for r in summary:
 m=r['median_cpu_ms'];text+=f"| {r['case']} | {r['limb']} | {r['rtol']:g} | {m['after_value']:.3f} | {m['before_gradient']:.3f} | {m['after_gradient']:.3f} | {r['reduction_percent']:.1f}% | +{r['added_percent']:.1f}% |\n"
text+='''
The principal remaining issue is the derivative replay's new radial/angular samples: carrying roots removes repeated solving work but does not yet eliminate this separate quadrature. An additional-cost target below 30% requires substantially more reuse than these changes achieve. The earlier raw call counts establish extra work, not a proof of CPU attribution.

## Correctness

- 86 conditions / 688 canonical components against the prior converged strict reference, unchanged criterion abs(delta) <= 1e-4 + 2e-4*abs(reference). Maximum budget ratio: '''+str(result['gradient_maximum_budget_ratio'])+'''. Includes 14 source disks, uniform/LD=.5 and additional LD=.1,.9,1.
- 14 selected canonical components / 28 step pairs against saved independently converged value finite differences. The value implementation is unchanged, so only the analytic gradients are reevaluated; raw plus/minus values are retained in the preceding phase.
- Current native point API: 88 physical-gradient comparisons pass, including all 11 physical parameters across the eight benchmark configurations.
- Current native CTest: 22/22 pass; value-only isolation remains tested.

## Rejected experiments and timing correction

`retained-material.json` passes 70/86; `retained-fixed.json` passes 67/86. Simply replaying the primal nodes is not accurate enough at several contacts. Angular order 8 passes 78/86; uniform angular order 12 with concavity passes 83/86. A hybrid uniform first-kind/primal-node rule with the existing difficult-interval charts passes 79/86 (`hybrid-uniform.json`); it too was rejected and the validated carried-anchor implementation restored. Retain these negative results; no error thresholds were relaxed.

Initial same-process comparisons were contaminated by GNU-unique local static quadrature tables shared between DSOs whose switch/table definitions differed. Inserting the order-24 table made that interference observable: old-library parameter evaluation counts changed. Only **isolated-final-1/2/3.json** support this report's performance claims. `paired-*`, `benchmark-fast-chart.json` and other non-isolated timings are exploratory and must not be used for speed claims. `isolated-order24.json` and `isolated-concave-angular12.json` use proper isolation but concern intermediate candidates.

`paired.py` now uses dlmopen(LM_ID_NEWLM) per library. Standalone-vs-isolated baseline checks match all work counters and numerical outputs to at most 2.24e-14 absolute difference (`loader-check.json`); paired primal values are bitwise identical. The previous phase's historical timings have not been re-audited here.

`profile.json` uses wall clocks inside CPU-time measurements on a preempted host. Its stage times are unsuitable for CPU attribution and are not used in this report; call counts alone remain diagnostic. The complex reciprocal micro-optimization gave little benefit and was reverted.

## Reproduction

From this checkout, build with the compile command in provenance.json. Run `check_saved.py carried-anchor.so RESULT.json`, `paired.py carried-anchor.so RESULT.json`, and `check_physical.py` using the myenv Python. Saved strict/FD inputs live in evidence/triple_gradient_shape_replay and evidence/triple_ld_local_precision; this phase does not rerun those unchanged high-accuracy values. `accepted-source`, source hashes, raw per-call timings and negative results are retained. No commit or push was made.
'''
(P/'REPORT.md').write_text(text)
files=[f for f in P.rglob('*')if f.is_file()and f.name!='SHA256SUMS'];(P/'SHA256SUMS').write_text(''.join(f'{sha(f)}  {f.relative_to(P)}\n'for f in sorted(files)))
print('saved',len(files),'artifacts; checks complete')
