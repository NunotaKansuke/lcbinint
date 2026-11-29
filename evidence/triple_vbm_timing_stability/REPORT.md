# Unchanged Singlepoly timing stability audit

One unchanged installed VBM DLL, all historical wrappers, CPU0, explicit Singlepoly U rtol1e-3 atol0, separate prepared object per wrapper and input. Interleave wrappers in rotated/reversed order, 4 warmups+24 timed calls per input, four independent repetitions. Record CPU0 scaling_cur_freq before/after every block; this is a sampled proxy, not actual per-call core-cycle measurement. Native wall and thread CPU time both retained. No CPU governor or system setting changes.

## Historical U rtol1e-3 matrix

| measurement | median CPU ms | same inputs/NPS | max relative mu difference |
|---|---|---|---|
| triple_natural_integral_benchmark/results.json | 0.531647 | True/True | 0 |
| triple_contact_common_optimization/final-matched.json | 0.501982 | True/True | 0 |
| triple_boundary_prediction/final-matched.json | 0.689722 | True/True | 0 |
| triple_fixed_ld_breakdown/final-matched.json | 0.546111 | True/True | 0 |

All twelve disks are the same and use the same requested tolerance. Work counts and returned values do not explain the historical timing change. The saved installed VBM DLL hashes in the natural and Horner provenance, and the current DLL hash, agree. SetMethod sets the instance SelectedMethod; no shared static method selector was found. Native timing fields show the same broad change, so this is not simply Python-call overhead.

## Live repeated unchanged-code comparison

| repetition | original wrapper ms | common wrapper ms | Horner wrapper ms | budget wrapper ms |
|---|---|---|---|---|
| 0 | 0.602017 | 0.597654 | 0.599100 | 0.599952 |
| 1 | 0.631037 | 0.630684 | 0.628692 | 0.632898 |
| 2 | 0.561219 | 0.569539 | 0.569543 | 0.558267 |
| 3 | 0.624881 | 0.618364 | 0.623839 | 0.624148 |

All repeated samples have unchanged NPS and annuli: True; maximum relative value difference from the original history: 0.
Median within-block difference across historical wrappers: 0.97%; maximum: 11.38%.

CPU0 uses intel_cpufreq, governor performance, turbo enabled; observed scaling_cur_freq samples range 2.700-3.899 GHz. Pinning CPU0 and using thread CPU time do not freeze execution speed. These frequency samples are proxies; no retrospective frequency logs exist, so frequency alone is not established as the complete cause of historical drift. Cache, other host activity and power state effects are not independently isolated.

## Consequences

Singlepoly was not optimized by the algebraic changes. Its historical times are nonmonotonic and are not stable absolute reference numbers. Do not compare absolute milliseconds across these runs as if host conditions were fixed. Alternating before/after and reference methods helps within-run comparisons, but it does not justify reporting narrow wins without repeat variability. Future performance reports should retain an immutable reference, repeat complete blocks, report per-point paired ratios and spread, and treat comparisons inside that spread as unresolved. CPU settings were not changed. Production numerical code was not changed in this audit.
