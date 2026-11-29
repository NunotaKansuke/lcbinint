# Polar speed optimization, 2026-10-14

Checkout: `/rogue1_8/nunota/lcbinint`, branch
`feature/boundary-error-and-discriminant-support`, base commit `285ce8e4`.
Changes are uncommitted. Preserve unrelated dirty/untracked work.

The accepted implementation keeps the original adaptive stopping rules and
boundary corrections. `adaptive_polar_impl.inc` uses bounded stack storage for
derivative-root recursion/radial cuts and reserves its column cache.
`adaptive_polar_polynomial.hpp` computes the same limb sextic through a compact
real formula, with geometry invariants precomputed and the rounded direction
norm retained. `finite_source_magnifier.cpp` includes that helper.

Full paired measurements: 7,216 inputs, 14,432 relative-target conditions,
CPU0/one thread, identical preplanned call boundaries, one untimed warmup and
three timed calls per target. Median baseline/candidate ratios are 1.238 and
1.240 for uniform 1e-3/1e-4, 1.211 and 1.192 for linear LD. Every condition
uses the baseline angular-column count. Maximum relative magnification change
among mutually accepted conditions is 4.50e-12. New acceptance disagreements
against the saved VBM references: zero.

Accepted results: `tests/diagnostics/results/recal2026/polar-speed-20261014/`
with paired records in `arithmetic-only-full/` and the main `REPORT.md`.
Updated figures: `figures/recal2026/polar-speed-vbm-six-panel-20261014/`.
Source and executable identities are recorded in manifests/provenance.

Independent checks: 798 conditions, 795 with validated independent references,
zero target violations on those references; 30 API/analytic checks passed;
424 fixed-polar values match bit for bit; 100,000 coefficient comparisons
against the original complex expansion passed.

The convergence-based stopping-rule candidate is rejected. Its full data and
source are preserved in `polar-speed-20261014/final-full/`, marked
`REJECTED.md`: IDs1717 (LD, 1e-4) and5099 (uniform, 1e-3) became new inaccurate
accepts. Smooth/tip indicator reductions were reverted before the accepted
arithmetic-only build. Do not restore those reductions from a pilot success.

Existing limits remain: three historical 1e-4 VBM-reference disagreements and
five unaccepted map-budget conditions. Bounded reference rechecks show a
state-sensitive/changed VBM value at1361, timeout at1366 for 1e-8, and a stable
disagreement at3486. None is resolved by this speed optimization. Keep
`certified=false`, `complete_error_model=false`; unchanged convergence under
native tolerance tightening alone is not an independent accuracy certificate.

Build: `cmake --build build-adaptive-production -j2`. Repeat paired measurements
with `polar_speed_optimization.py --name NEW_NAME --full`, using the saved
`baseline-runner`; use `polar_speed_validation.py --name NEW_NAME` and the
existing `polar_local_adaptive_check.py` with a distinct
`POLAR_CHECK_OUTPUT_DIR`. `polar_speed_report.py` regenerates the accepted
saved figures/report. Inputs use native source coordinates `(time,y)`,
native q=1/q_input; VBM reference calls use `(-time,y)` and q_input.
