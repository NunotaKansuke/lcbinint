from pathlib import Path
p=Path('evidence/triple_coupled_optimization/PROGRESS.md');s=p.read_text();a=s.index('## Latest build');s=s[:a]+'''## Current validated and rejected candidates

- `patterson-physical-fields.so`, `patterson-hermite.so`, `patterson-moments.so`: broad 120/120. Hermite adds a safeguarded endpoint predictor; scalar physical Newton and all root-count/membership checks remain. Predict-only improvement is small.
- First-order moving critical density now shares scalar logarithmic derivatives; agreement with original mixed transport is 1890 components, max scaled error 3.98e-16. `patterson-moments.so` integrates local coefficient sensitivities and flux together, then pulls all eight canonical RHS back once per cell, with broad 120/120 and paired independent FD gates. Large LD improves, still far above <=30% overhead.
- `patterson-wide-uniform.so`: 120/120 broad. Wider smooth transformed U cells reduce duplicate radial work; paired contact U overhead around 49-51%, large U around 87-100%. Absolute times vary; use each paired JSON only.
- `patterson-monotone.so`: 120/120 and 86/86; extra monotonicity proof did not improve LD speed, disabled again. The unsuccessful helper is not needed in final code.
- `patterson-weighted.so` / `patterson-weighted7.so`: rejected (106/120 and 116/120, respectively, and paired independent FD failure). Same-node weighted rules pass 114 analytic moments, max 7.41e-17, but isolated-band status alone does not establish that complex radial geometry can be skipped. Do not adopt this shortcut. Next check is to retain complex-pair discovery and select a weighted rule only when that discovery finds no chart.
- `patterson-exact-annulus.so`: being compiled; ports existing exact full-circle U integral and its moving-boundary gradient to the new first-order panel. Not yet validated. Production route still unchanged.

Timing scripts pin CPU 0, use thread CPU time, 4 warmups and 24 rotated/reversed samples, and use dlmopen isolation. Frequencies are uncontrolled; compare within each paired JSON, never absolute numbers across separate runs. Every paired benchmark asserts saved independent FD agreement. Native full rebuild / CTest / public parity remain to be done after selecting a validated final candidate.
''';p.write_text(s)
