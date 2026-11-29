from pathlib import Path
import json,statistics as S,hashlib,subprocess,difflib,shutil,datetime,platform
P=Path(__file__).resolve().parent;R=P.parent.parent
read=lambda f:json.loads((P/f).read_text());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
validation=read('validation-accepted.json')['rows'];holdout=read('new-holdout-accepted.json')['rows'];assert len(validation)==86 and all(r['valid']for r in validation);assert len(holdout)==24 and all(r['valid']for r in holdout)
for r in validation:
 ref=r['reference'];assert ref[2]and ref[3]and ref[4]
 r['value_relative_error_fraction']=abs(r['output'][0]-ref[0])/(r['rtol']*abs(ref[0]));assert r['value_relative_error_fraction']<=1
saved=read('independent-saved-fd-accepted.json');fresh=read('fresh-fd-accepted.json');physical=read('physical-final.json');assert physical['status']=='PASS'and len(physical['rows'])==88
ctest=(P/'ctest-accepted.log').read_text();assert '100% tests passed, 0 tests failed out of 23'in ctest
benches=[read(f'benchmark-accepted-{i}.json')for i in [1,2,3]];stats=[]
for j,r in enumerate(benches[0]['rows']):
 items=[b['rows'][j]for b in benches];reduction=[100*(1-1/a['gradient_speedup'])for a in items];added=[a['added_percent']for a in items]
 assert all(a['output']['after_value'][6]==0 for a in items)
 stats.append(dict(case=r['case'],limb=r['limb'],rtol=r['rtol'],median_cpu_ms={k:S.median(a['median_cpu_ms'][k]for a in items)for k in r['median_cpu_ms']},time_reduction_percent=S.median(reduction),time_reduction_range=[min(reduction),max(reduction)],added_percent=S.median(added),before_parameter_jets=r['output']['before_gradient'][6],after_parameter_jets=r['output']['after_gradient'][6],before_quad_samples=r['output']['before_gradient'][7],after_quad_samples=r['output']['after_gradient'][7]))
result=dict(status='bounded_validation_passed_added_cost_target_not_met',goal_maximum_added_percent=30,reference_conditions=110,reference_components=880,old_matrix_max_gradient_budget_ratio=max(r['ratio']for r in validation),new_holdout_max_gradient_budget_ratio=max(r['gradient_budget_ratio']for r in holdout),old_matrix_max_value_error_fraction=max(r['value_relative_error_fraction']for r in validation),new_holdout_before_failures=[dict(index=r['index'],limb=r['limb'],rtol=r['rtol'],ratio=r['before_gradient_budget_ratio'])for r in holdout if r['before_gradient_budget_ratio']>1],saved_fd_components=len(saved['rows']),saved_fd_pairs=sum(len(r['steps'])for r in saved['rows']),fresh_unique_fd_pairs=fresh['unique_value_pairs'],fresh_analytic_conditions=len(fresh['rows']),fresh_comparisons=sum(len(r['steps'])for r in fresh['rows']),physical_components=len(physical['rows']),ctest='23/23 PASS',timing=stats)
(P/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
files=['src/lcbinint/magnification/algebraic_boundary/triple/gradient_hermite.hpp','src/lcbinint/magnification/algebraic_boundary/triple/gradient_hermite_replay.hpp','src/lcbinint/magnification/algebraic_boundary/triple/gradient_replay.hpp','src/lcbinint/magnification/algebraic_boundary/triple/gradient_angular_chart.hpp','src/lcbinint/magnification/algebraic_boundary/triple/radial_panel.hpp','tests/triple_algebraic/test_gradient_hermite.cpp','tests/triple_algebraic/CMakeLists.txt','docs/python/triple-algebraic.md']
(P/'accepted-source').mkdir(exist_ok=True)
for name in files:
 out=P/'accepted-source'/name;out.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(R/name,out)
before={'src/lcbinint/magnification/algebraic_boundary/triple/gradient_replay.hpp':'before-gradient_replay.hpp','src/lcbinint/magnification/algebraic_boundary/triple/gradient_angular_chart.hpp':'before-gradient_angular_chart.hpp','src/lcbinint/magnification/algebraic_boundary/triple/radial_panel.hpp':'before-radial_panel.hpp','tests/triple_algebraic/CMakeLists.txt':'before-CMakeLists.txt','docs/python/triple-algebraic.md':'before-triple-algebraic.md'}
patch=[]
for name in files:
 a=(P/before[name]).read_text().splitlines(True)if name in before else[];b=(R/name).read_text().splitlines(True);patch.extend(difflib.unified_diff(a,b,fromfile='before/'+name if a else'/dev/null',tofile='after/'+name))
(P/'implementation.diff').write_text(''.join(patch));(P/'git-status.txt').write_text(subprocess.check_output(['git','status','--short'],cwd=R,text=True))
source=list((R/'src/lcbinint/magnification/algebraic_boundary/triple').glob('*.hpp'))+[R/f for f in files if not f.startswith('src/')]+[R/'python/bind_triple_algebraic.cpp',R/'python/bind_lc.cpp',R/'src/lcbinint/model/triple_lens_geometry.cpp']
prov=dict(timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),cwd=str(R),host=platform.node(),machine=platform.machine(),branch=subprocess.check_output(['git','branch','--show-current'],cwd=R,text=True).strip(),head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),compiler=subprocess.check_output(['c++','--version'],text=True).splitlines()[0],phase_source_files=files,source_sha256={str(f.relative_to(R)):sha(f)for f in source},binaries_sha256={str(f.relative_to(R)):sha(f)for f in [P/'final.so',P.parent/'triple_gradient_retained_nodes/carried-anchor.so',*(R/'build-triple-native').glob('_lcbinint*.so')]},benchmark='CPU 0; thread_time_ns; per-route prepared state; 4 warm + 24 rotated/reversed samples; 3 repetitions; dlmopen isolated ELF namespaces; frequency uncontrolled; C++ kernels are serial',compile_command='TMPDIR=$PWD/evidence/triple_gradient_hermite_reuse/compiler-tmp c++ -O3 -DNDEBUG -std=c++17 -fPIC -shared -fno-fast-math -ffp-contract=off -Isrc evidence/triple_gradient_hermite_reuse/kernel.cpp build-triple-native/CMakeFiles/lcbinint_lightcurve.dir/src/lcbinint/model/triple_lens_geometry.cpp.o build-triple-native/liblcbinint_magnification.a -o evidence/triple_gradient_hermite_reuse/final.so -lquadmath')
(P/'provenance.json').write_text(json.dumps(prov,indent=2)+'\n')
report='''# Triple tangent integration with retained radial samples

The new path reduces gradient-call time, but the target of at most 30% added cost over values is **not met**. This phase changes the integration method rather than only reducing a fixed Gaussian order. Values alone still run no tangent kernels. Default derivatives remain finite/usable candidates, not individually precision-certified results.

## Implementation

A converged primal already owns radial samples and angular roots. A confluent Hermite rule now integrates a function and its radial slope at those existing radii. For n retained cosine nodes it reproduces polynomials through degree 2n-1; unweighted panels use Legendre moments, and fold-weighted panels use second-kind Chebyshev moments. Parameter/spatial mixed jets are analytic, with independent finite-difference checks.

The reuse gate checks the interpolated boundary against the original lens equation at eight independent radial witnesses. LD additionally checks the interpolated **square-root intensity**, including the full-circle case and its angular seam. These are spatial/value checks with a fixed 1e-6 geometric threshold. No estimated parameter-derivative error selects or refines the mesh. Interpolation witnesses are practical guards, not a rigorous uniform error enclosure.

An accepted panel bypasses complex-event search and the creation/polishing of new Gaussian radii. A rejected panel alone uses the incumbent material/Gaussian/hyperbolic replay; all accepted primal samples, support proofs and coefficient caches remain retained. Partial speculative tangent sums of a rejected panel are not reused. This is a remaining opportunity for finer local repair.

At retained radii the LD kernel uses the fixed-angle shape derivative of sqrt(phi), whose endpoint weight is first-kind rather than second-kind. The angular boundary flux itself vanishes. Angular transport supplies the radial derivative of that density without differentiating the numerical chart. Regular LD arcs use the odd nodes of a canonical level of at least 5 (16 first-kind nodes); this shares the dyadic node family, **not necessarily all already evaluated primal angular samples**. Positive-minimum chart geometry is shared with the incumbent replay.

Endpoint mixed jets are evaluated once, avoiding a separate parameter-jet evaluation followed by the mixed jet. A retained endpoint satisfying the incumbent Newton stopping criterion and roundoff guard skips spatial repolishing. Ordinary arithmetic is double; a Hermite sample requiring unavailable promoted mixed arithmetic falls back to the incumbent panel route, whose endpoint/sample quad repairs remain local.

For a uniform band proved to cover a full angular circle, area density is exactly 2*pi*R. Both value-only and tangent paths integrate its annular area analytically; the tangent uses boundary motion. This removes radius samples for that subdomain and retains a floating-point rounding estimate. Global event-radius uncertainty accounting is unchanged. It is an image-domain subintegral, not a source-disk/hexadecapole shortcut.

## Matched point-integrator timing

The baseline is the preceding accepted `triple_gradient_retained_nodes/carried-anchor.so`, using the same value-only error policy. Both before/after gradients are checked against saved converged physical finite differences **on every timed call**. Canonical geometry is recorded in each raw JSON. The two disks are:

- contact: X=.1, Y=.15, rho=.15;
- large_contact: X=.1258549239677236, Y=.06379371886791989, rho=.3.

Both use lenses [0,1,-.4+.6i], masses [.72,.20,.08], uniform or linear LD=.5, atol=0, rtol=1e-3/1e-4. Timing includes prepared support-plan access and integration, excluding compilation, imports and I/O. Each route has its own prepared state; CPU 0, thread CPU time, four warm calls and 24 rotated/reversed measured calls, three repetitions. Table/cache cold initialization is excluded. Clock frequency is uncontrolled. Ratios are medians of the three paired ratios; absolute times are medians of three run medians.

| case | limb | rtol | value ms | before gradient ms | after gradient ms | time reduction | added cost |
|---|---:|---:|---:|---:|---:|---:|---:|
'''
for r in stats:
 m=r['median_cpu_ms'];report+=f"| {r['case']} | {r['limb']} | {r['rtol']:g} | {m['after_value']:.3f} | {m['before_gradient']:.3f} | {m['after_gradient']:.3f} | {r['time_reduction_percent']:.1f}% | +{r['added_percent']:.1f}% |\n"
report+='''
The value route is approximately unchanged on these two disks; the analytic full-annulus improvement applies only where that subdomain occurs. Work counts and reuse counts are in `work-accepted.json`. They count parameter jets and selected topology operations, not total CPU attribution. LD still creates angular tangent samples and retains Gaussian replay on geometrically unresolved panels. Those costs, plus localizing the remaining panel fallback, are the next main opportunities.

The paired harness uses a new ELF namespace for each DSO to prevent GNU-unique quadrature table sharing. Standalone-vs-isolated validation matches parameter-work counts and flags, with numerical deltas <=2.24e-14. The baseline has one borderline quad sample differing between namespaces; it is explicitly recorded in `loader-check.json`, not interpreted as a meaningful fallback-rate change. Only `benchmark-accepted-1/2/3.json` support the final timing table; earlier files concern exploratory candidates.

## Correctness and limits

- Existing 86 conditions / 688 canonical derivatives against independently converged prior strict references: all pass unchanged abs(delta) <= 1e-4 + 2e-4*abs(reference). Maximum budget ratio: '''+f"{result['old_matrix_max_gradient_budget_ratio']:.6f}"+'''. Value relative-error/requested-tolerance ratio is at most '''+f"{result['old_matrix_max_value_error_fraction']:.6f}"+'''.
- Six new perturbed caustic-contact geometries, U/LD=.5 and both tolerances: 24 more conditions / 192 components pass. Maximum gradient budget ratio: '''+f"{result['new_holdout_max_gradient_budget_ratio']:.6f}"+'''. The previous accepted baseline exceeds the same reference criterion once (fixture 4, LD=.5, rtol=1e-3, ratio 1.03176); that discrepancy is retained, not excluded from validation.
- Four previously difficult geometries: 14 selected components / 28 saved, independently converged value FD step pairs pass. Those previous-version values target the same flux; the uniform full-annulus value implementation has changed, so they are not described as unchanged-code FD pairs.
- New current-phase value computations at a perturbed low-mass contact: six components and 12 unique two-step FD pairs, checked against analytic gradients at both requested tolerances (12 analytic conditions / 24 comparisons). Raw plus/minus outputs, convergence/support flags and steps are retained in `fresh-fd.json`; final reevaluation is `fresh-fd-accepted.json`. Value code is identical between that in-phase value kernel and the final density/endpoint cleanup.
- Current native direct point API: all 88 physical-gradient comparisons pass. Package/extension origin is asserted to be this checkout's build.
- Native CTest: **23/23 pass**. New tests check all Hermite polynomial moments, the interpolation witnesses, analytic mixed jets against two-step independent geometry differences, pointwise transported LD densities, resolved non-charted integrated transport, and zero-sample exact uniform-annulus value/tangent paths.

The tangent's radius normalization still uses the tangent quadrature's own flux; substituting the looser requested primal flux would inject a spurious 2*delta(mu)/rho term. Returned magnifications still obey the requested value tolerance. Gradient validity/precision metadata remains unchanged: finite complete-support output does not certify each derivative's error.

## Negative experiments retained

- A low-order first-kind angular rule without the new reuse guards passes only 58/86.
- Unguarded uniform Hermite reuse passes 81/86; boundary-residual checking is necessary.
- LD Hermite without intensity checking passes 78/86. Checking phi alone passes 83/86; checking sqrt(phi) and full-circle intensity is necessary.
- A uniformly tighter boundary gate did not cure the remaining LD weighting issue. The accepted fixed-angle/first-kind formulation passes all 86 and the new holdout.

An attempted integrated spatial-derivative unit also differentiated the error of a finite-order moving angular chart. At the low-mass fixture, R=.9, the incumbent chart has flux 3.53015200377 versus an independently refined 3.53018307957; its intermediate radial flux derivative is 53.7504 versus a converged value FD near 53.784284. This local intermediate quantity is not individually certified. `diagnose_transport.log` preserves the independent value step study. Transport calculus is therefore checked pointwise against the independent geometry evaluator, and on resolved non-charted integration rules; all charted whole-integrator conditions remain in the 110-condition campaign. No acceptance thresholds were relaxed. A coarse 1e-5 spatial FD step near a fold was also refined to 3e-6/1e-6 after its truncation error was observed; the original failed logs are retained.

## Reproduction and provenance

From the checkout in `provenance.json`, compile with its command and run:

```
python evidence/triple_gradient_hermite_reuse/check_saved.py final.so RESULT.json
python evidence/triple_gradient_hermite_reuse/new_holdout.py final.so RESULT.json
python evidence/triple_gradient_hermite_reuse/paired.py final.so RESULT.json
python evidence/triple_gradient_hermite_reuse/work_breakdown.py final.so RESULT.json
```

Use the myenv Python for native API checks. Native build: `TMPDIR=$PWD/evidence/triple_gradient_hermite_reuse/compiler-tmp cmake --build build-triple-native -j2`; tests: `ctest --test-dir build-triple-native -R '^triple_' --output-on-failure`. The FD/reference sources live in the preceding evidence directories named in the scripts.

`implementation.diff` compares only this phase with its saved dirty baseline. `accepted-source`, source/native/kernel hashes, raw timings, intermediate failures and `SHA256SUMS` are retained. Unrelated dirty work is preserved. No commit or push was made.
'''
(P/'REPORT.md').write_text(report)
last=R/'build-triple-native/Testing/Temporary/LastTest.log'
if last.exists():shutil.copyfile(last,P/'ctest-values.log')
fs=sorted(f for f in P.rglob('*')if f.is_file()and f.name!='SHA256SUMS');(P/'SHA256SUMS').write_text(''.join(f'{sha(f)}  {f.relative_to(P)}\n'for f in fs));print('PASS: summary/report/provenance saved;',len(fs),'artifacts')
