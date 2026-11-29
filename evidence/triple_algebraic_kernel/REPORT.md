# Triple algebraic finite-source integration: delivery evidence

The static triple backend is implemented end to end: uniform/linear-limb values,
analytic derivatives, a physical-coordinate standalone API, explicit LightCurve
routing, diagnostics and CMake/CTest registration. The ordinary triple default
backend is unchanged. Baseline checkout: `experiment/algebraic_boundary` at
`50d5073e138329ea36beb5fcace504605096684a`; unrelated dirty JAX work was preserved.

## Delivered interfaces and numerical contracts

- Python `lcbinint.triple_algebraic`: three distinct positive normalized masses,
  arbitrary complex positions, source position and positive source radius;
  optional 11 physical-coordinate derivatives and canonical error estimates.
- `LightCurve(lens="triple", options=Options(finite_source_backend="algebraic_boundary"))`:
  static native values and ten analytic parameter derivatives through
  `info(..., with_gradient=True)`. Both existing coordinate conventions work.
- C++ `FiniteSourceMagnifier::algebraic_boundary_triple_mag` and the templated
  `triple::integrate<false/true>` kernel. Internal frame derivatives are analytic.
- Binary64 by default; local interval/quad promotion only for unresolved
  root/event geometry and sensitive samples. Value-only instantiations contain
  no parameter derivative loops/storage. Global support search is not restarted
  on a local precision promotion.
- Incumbent outward arithmetic, environment guards, canonical nested rules,
  interpolation matrices and fold maps are reused. Binary value, tangent and
  triple controllers now share the unchanged default safety factor 2 and
  interpolation-detail floor 0.125 through `QuadratureErrorPolicy`.
- Bivariate Bernstein coefficients survive subdivision/restriction; angular
  samples survive p-refinement; radial workspaces are retained across p/h and
  angular-only refinement. Epoch-local registries reject stale geometry/settings.
- Missing candidates are NaN with failure flags, rather than initialized zero.
  LightCurve follows the existing missing-finite-candidate exception contract.
  Budget/precision failures never silently invoke another integral or loosen
  tolerances. Coverage, value convergence and gradient reliability remain separate.

## Final validation

Native Release CTest: **12/12 passed**, including the existing core and public
Python API. Assertions-enabled Debug kernels: **10/10 passed**. Five selected
existing Python binary regressions also passed (native gradient contract,
scalar/controller and parameter-container reuse, nonfinite candidates).

The registered tests cover:

- 200 deterministic geometries / 2,600 independent direct-map polynomial checks;
  existing binary quartic limit, reflection, coincident-lens limit, reciprocal
  chart and local derivatives at two finite-difference steps.
- 60 radii against independent 32,768-node angular membership; full circles;
  rho=1e-7 close-root arcs; local quad escalation; disabled escalation, budget
  and floating-environment rejection.
- Both 8x6 Bernstein charts and retained restriction against 162 independent
  quad point polynomial evaluations; physical event residuals and two-root
  transitions around the representative 12 simple folds.
- Analytic one-radius and fixed-panel derivatives; independent angular/radial
  midpoint checks; exact nested sample reuse and value-only zero derivative work.
- Complete values/gradients for collinear axial, fully symmetric, and two-planet
  geometries with mass ratios 1e-3 and 1e-4. Physical-coordinate translation/
  rotation invariances, native LightCurve columns and missing-candidate behavior.

`final-public-vbm.json` and `final-public-lcbinint.json` record all ten public
parameter derivatives at steps 3e-4 and 1e-4: 40 central-difference estimates,
80 value calls, and two fused analytic calls. Step reduction shows the expected
truncation convergence. Richardson-extrapolated maximum differences were about
3.53e-8 and 1.52e-9 respectively. These are same-value-engine derivative checks,
not independent physical-model certification.

## Independent flux comparisons

The independently adaptive Gauss–Kronrod 61 test integrates the original mapped
brightness with a different inner/outer quadrature. It shares the verified
angular topology and event support plan, so it is an independent quadrature
check rather than an independent support solver. All four full-integral checks
passed their unchanged 2e-7 absolute gate; observed linear-limb differences were:

| case | linear-limb magnification (GK) | absolute difference |
| --- | ---: | ---: |
| contact | 8.630749933917409 | 1.93e-11 |
| regular | 1.787921539357601 | 5.16e-12 |
| large | 5.946865971992613 | 1.64e-11 |
| asymmetric | 2.954211765344360 | 4.18e-12 |

Saved `final-reference-*.json` additionally compare five geometries with the
installed VBM uniform-source contour solver, independently testing complete
magnification/support. All uniform comparisons pass; differences are at most
about 8.1e-9. Values and analytic gradient reliability also pass in every case.
The value-only parameter-derivative evaluation count is zero in all five cases.

VBM dark-source comparisons remain explicitly **inconclusive** for contact,
large and asymmetric cases: discrepancies of about 6.8e-6, 3.0e-5 and 6.6e-6
persist despite small tolerance-step differences. The separate GK checks above
support the algebraic flux. The installed VBM source has an annular cap and
stronger reference attempts included crashes; this is not a diagnosed VBM bug
or proof of the discrepancy's cause. Initial failed comparisons and aborted
reference attempts were preserved; no agreement threshold was widened to hide
these differences. The regular/planet dark comparisons pass directly.

## Bounded cost observations

Retaining Bernstein tensors reduced the representative contact event search from
about 80,000 direct interval boxes to 1,177. The two-planet example, previously
exhausting 1,000,000 boxes, completed in 2,737 boxes. These are observed search
counts under the implementation changes, not universal timing/speedup claims.
Local quad sample counts remain a subset of sample evaluations, and parameter
work is omitted entirely on the value route. Final per-case counts are in the
reference JSON files; their wall times are diagnostic, not a matched benchmark.

## Reproduction and provenance

All builds/artifacts are under this checkout. `manifest.json` records source,
test, binding, binary and evidence hashes. Source identity includes dirty changes;
the baseline commit alone is insufficient to reproduce this implementation.

```sh
GSL_ROOT=/home/nunota/.miniconda3/envs/myenv cmake -S . -B build-triple-native \
  -DCMAKE_BUILD_TYPE=Release -DLCBININT_ENABLE_JAX_FFI=OFF \
  -DLCBININT_ENABLE_OPENMP=OFF -DLCBININT_BUILD_TESTS=ON
cmake --build build-triple-native -j1
ctest --test-dir build-triple-native --output-on-failure

cmake -S tests/triple_algebraic -B build-triple-algebraic-checked \
  -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_FLAGS=-D_GLIBCXX_ASSERTIONS
cmake --build build-triple-algebraic-checked -j1
ctest --test-dir build-triple-algebraic-checked --output-on-failure

python tests/triple_algebraic/validate_public.py --build build-triple-native \
  --param-type vbm --output evidence/triple_algebraic_kernel/final-public-vbm.json
# Repeat with --param-type lcbinint.
```

Validation scripts explicitly verify the active-checkout package/extension path;
the host's installed editable-import finder otherwise overrides PYTHONPATH.
The initial sanitizer attempt could not link the host's missing libasan shared
library; no sanitizer success is claimed. Native and assertion builds are the
observed checks.

Supported scope is static, positive-radius, single-source triples with uniform
or linear limb darkening. Dynamic effects, JAX tracing, quadratic LD, collapsed
systems and formal full-flux/gradient enclosures are outside this implementation.
Degeneracies and exhausted numerical budgets are explicit failure states, not
accepted scientific results. Usage: `docs/python/triple-algebraic.md`.
