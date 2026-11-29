# VBM direct-point timing and accuracy audit

The previous benchmark called the intended VBM finite-source APIs with the intended linear limb coefficient and relative-only goals. No swapped LD argument or missing coefficient was found. However, three-repeat separate-process timing did not support interpreting small uniform/LD reversals; VBM's integration method was fixed to Singlepoly, its internal work counters were absent, and its values had not been systematically checked against strict references. This audit replaces those comparisons with explicit method, workload, error, and failure accounting.

## Findings

1. **Cheap LD is real in weak finite-source conditions.** VBM 5.5's LD driver adaptively integrates annuli. In the regular/far fixtures it stops at one annulus at both requested tolerances, because the LD correction is smaller than the requested error. Such a result need not cost many uniform integrals. At the original regular point and rtol=1e-4, the one-annulus LD result differs from the strict LD reference by 4.72e-5 relatively, satisfying the request.
2. **The small timing reversal does not persist in paired measurements.** Uniform and LD calls were alternated on the same object, same coordinates and tolerance, with call order balanced. Each method/tolerance/geometry has 63 measured pairs after one excluded cycle. For regular/far, the median within-pair LD/uniform ratio is 1.009–1.037; NPS is one higher for LD, and every LD call has one annulus. Separate aggregate medians can still reverse slightly under host noise. Planetary rtol=1e-4 sometimes needs more work: median within-pair ratio 1.73–1.92, rather than this cheap one-annulus regime. See interleave.json and interleave-accuracy.json.
3. **Method choice matters but did not inflate the old speed gain.** Installed VBM's constructor defaults to Nopoly; the old runner explicitly selected Singlepoly. This audit includes Singlepoly, Multipoly and Nopoly separately. Singlepoly is fastest in all 36 tested fresh-source configurations. That finding is limited to these inputs, not a universal recommendation. Nopoly is typically slower in this matrix. Constructor-default controls reproduce Nopoly behavior.
4. **A nonfinite result must not count as a successful fast integration.** At the original exactly symmetric point, Nopoly LD returns NaN at both rtol=1e-3 and 1e-4. The direct installed Python API reproduces it, including a fresh constructor with no SetMethod call. These 16 measured repeats are retained as failures. All eight nearby fresh coordinates in each condition are finite and within the requested tolerance. Singlepoly and Multipoly do not show that failure here. This is a reproduced behavior of the installed 5.5 binary, not a claim about other versions or all Nopoly configurations.
5. **Reported VBM error is not a proven total bound.** The LD driver exposes its annular controller's currerr as therr; a one-annulus uniform-profile control can report zero while the underlying contour approximation has nonzero error. Several finite results exceed therr plus reference error while still meeting the requested tolerance. Therefore this audit gates accuracy using actual reference discrepancies, not therr alone. Annulus counts and boundary samples are diagnostics, not a convergence certificate.

## Matched comparisons

- Same source/lens coordinates, masses, rho, linear coefficient u=0 or 0.5, rtol=1e-3/1e-4 and atol=0.
- Direct integrators only. No light-curve API or point/hex LightCurve shortcut.
- Both engines are called through the same C ABI shim. Each duration is measured inside C++ with steady_clock, enclosing the numerical call. Python/ctypes dispatch, source-frame transformation, object construction and lens geometry installation are excluded for both. Algebraic support discovery is included. Geometry caches are warm; no flux result cache was added.
- VBM calls are linked to the **installed VBMicrolensing.so**, not a new build of its numerical implementation. The shim only sets options, calls the original method, reads public counters and measures time. Direct Python/shim parity passes 18 controls, including nonfinite behavior. No parallel calls into VBM's static scratch state.
- CPU affinity 0, one worker at a time, no overlapping reference calculations during timing. One warmup, eight repeated original coordinates, eight distinct source coordinates, identical source order for both engines. Condition order is deterministically shuffled. Each table entry is the median of the eight fresh-coordinate durations; different coordinates are a small workload distribution, not repetitions of one point.
- Nine geometries, two tolerances, two profiles, four engines: 2,304 measured calls. Additional uniform-through-LD/default-method controls add 192 measured calls. Total **2,496** measured calls after warmups. 162 strict algebraic references cover every unique tested source/profile; all converge with rtol=1e-8, atol=0, maximum_refinements=1024. Baseline coordinates reuse preserved strict-reference64 artifacts; all 144 offset-source references were generated here.
- Algebraic: 576/576 finite, converged, within request; max measured relative difference 3.477e-5. Singlepoly: 640/640 within request including controls; Multipoly: 576/576 within request. Nopoly: 624/640 within request, 16 nonfinite failures described above. Constructor-default controls: 64/64 within request. No accuracy failures among finite results; no missing reference. All 2,268 measured calls from the separate uniform/LD interleaving experiment also meet the requested accuracy.

Selected **fresh-coordinate** medians in milliseconds:

| Fixture | rtol | Profile | Algebraic | VBM Singlepoly | VBM Nopoly |
|---|---:|---|---:|---:|---:|
| contact | 1e-3 | uniform | 2.527 | 0.503 | 1.470 |
| contact | 1e-3 | LD 0.5 | 3.631 | 9.361 | 28.182 |
| contact | 1e-4 | uniform | 2.542 | 0.864 | 2.737 |
| contact | 1e-4 | LD 0.5 | 4.023 | 44.524 | 143.598 |
| regular | 1e-4 | uniform | 0.286 | 0.178 | 0.505 |
| regular | 1e-4 | LD 0.5 | 0.861 | 0.183 | 0.448 |
| planet | 1e-4 | LD 0.5 | 0.232 | 0.401 | 1.209 |
| large | 1e-4 | LD 0.5 | 6.863 | 51.256 | 166.398 |

These results preserve the conclusion that representative contact LD is faster algebraically (about 2.6x and 11.1x against the fastest tested VBM method here). Uniform contact still loses against Singlepoly, and ordinary weak-LD positions can favor VBM. Comparing only against the slower default Nopoly would overstate the useful performance target. There is no blanket 'all LD wins' claim.

## Source audit

Installed package version 5.5; lib/VBMicrolensingLibrary.cpp:

- Constructor, around line 332: SelectedMethod=Nopoly.
- Uniform contour driver, around lines 2676–2930: absolute area error Tol*pi*rho^2, relative area error RelTol*Mag; Mag and error normalized afterward. Relative scaling is dimensionally consistent.
- MultiMagDark, around lines 3021–3197: captures member Tol as Tolv, sets member Tol from fourth argument, then applies both Tolv and RelTol in its annular loop. The old runner sets **both member Tol and fourth argument to zero**, so there was no hidden default 0.01 outer absolute goal.
- LDprofile, around lines 6197–6210: linear u convention matches algebraic I=1-u+u*sqrt(1-r^2), with the same normalization.
- Direct bindings, around lines 1959–1988: MultiMag takes x,y,rho; MultiMagDark takes x,y,rho,absolute_goal. The fourth argument is accuracy, not the LD coefficient; a1 is correctly set separately.

Local source copies and hashes are preserved under installed-source/ and provenance.json. Previous reports remain historical records; this audit is the comparison authority for these fixtures.

## Reproduction and limits

run.py compiles no algorithms; it calls kernel.so through worker processes and persists every condition under rows/. references.py computes/reuses strict references; summarize.py checks every measured value, writes summary.csv/json and lists failures. interleave.py performs the balanced paired uniform/LD control. check_binding.py checks the shim against the installed public Python calls. kernel-build.sh records the shim build command.

The first harness attempt declared one extra ctypes argument and failed before any numerical calls. Its files are preserved under failed-ffi-signature/; they are excluded from measured results. The corrected signature is checked by Python/shim parity.

The strict algebraic reference is algorithmically separate from VBM, but shares angular/root machinery with the optimized algebraic engine; it is not mathematical ground truth. Existing independent quadrature checks and event coverage tests support the algebraic implementation, without certifying every possible triple geometry. The timing spread is empirical on a shared host, not a confidence interval. No production solver code, numerical tolerance or default backend changed during this audit.
