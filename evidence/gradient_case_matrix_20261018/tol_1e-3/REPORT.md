# Other light-curve timing cases, 2026-10-18

experiment/algebraic_boundary, HEAD e740210b plus existing optimizations. No implementation changes. Before is the saved easy_gradient_20261018/before-package build (after the earlier root-handoff/repair optimizations, before the later disk-cover, workspace-retention and interval-first screen optimizations). Current is build-route-unified. Native hashes in native-hashes.json. This is not a comparison to the original unoptimized e740 build.

All inputs explicitly use VBM parameter convention, float64, absolute and relative tolerance 1e-3; LD=0 or0.5 except saved case107 (LD=.999999). Timing is public value-only or fused-gradient API with diagnostics, including target geometry and route/seed preparation; no compilation/import or construction of LightCurve is timed. Three repetitions, median. Each paired repetition is a fresh subprocess warmed on a different lens. Value and gradient use distinct new LightCurve objects; order alternates. Therefore target model caches are not reused between repeats or modes. One pinned CPU, OMP/OpenBLAS threads=1. No VBM timings are implied.

Uniform/LD pairs deliberately share physical parameters; inputs.json records all parameters/time spans and run.py reproduces the experiment. Ordinary cases have401 epochs, four saved cases have33. The warmup lens differs from every target.

| Case | N | Value ms | Gradient before ms | Gradient current ms | Change | Gradient/value | point/hex/integral |
|---|---:|---:|---:|---:|---:|---:|---|
| ordinary_uniform | 401 | 4.257 | 4.435 | 4.066 | -8.3% | 0.96 | 385/13/3 |
| ordinary_LD | 401 | 9.112 | 9.247 | 8.899 | -3.8% | 0.98 | 385/13/3 |
| close_planet_uniform | 401 | 0.465 | 0.714 | 0.692 | -3.0% | 1.49 | 401/0/0 |
| close_planet_LD | 401 | 0.461 | 0.771 | 0.758 | -1.7% | 1.64 | 401/0/0 |
| wide_planet_uniform | 401 | 0.453 | 0.692 | 0.698 | +0.9% | 1.54 | 401/0/0 |
| wide_planet_LD | 401 | 0.456 | 0.763 | 0.761 | -0.2% | 1.67 | 401/0/0 |
| resonant_uniform | 401 | 5.827 | 7.205 | 6.572 | -8.8% | 1.13 | 365/23/13 |
| resonant_LD | 401 | 10.787 | 12.265 | 11.685 | -4.7% | 1.08 | 365/23/13 |
| equal_mass_uniform | 401 | 4.434 | 4.864 | 4.308 | -11.4% | 0.97 | 377/21/3 |
| equal_mass_LD | 401 | 9.296 | 9.774 | 9.155 | -6.3% | 0.98 | 377/21/3 |
| large_source_uniform | 401 | 30.891 | 69.501 | 63.413 | -8.8% | 2.05 | 169/113/119 |
| large_source_LD | 401 | 37.246 | 84.116 | 76.449 | -9.1% | 2.05 | 169/113/119 |
| case_033 | 33 | 4.564 | 34.771 | 34.799 | +0.1% | 7.62 | 4/28/1 |
| case_081 | 33 | 10.131 | 11.173 | 9.990 | -10.6% | 0.99 | 0/29/4 |
| case_107 | 33 | 0.112 | 0.147 | 0.145 | -1.9% | 1.29 | 33/0/0 |
| case_117 | 33 | 19.866 | 59.970 | 59.074 | -1.5% | 2.97 | 0/0/33 |

All16 inputs retain the same route counts in both builds and both modes, and finite output values/gradients. Flags and value/fused differences are in comparison.json; finite output and convergence do not certify gradient accuracy. Sub-millisecond curve changes of a few percent are near timing variation; three repetitions do not establish universal speedups. Ratios below1 occur because the derivative lane has an existing different coordinate/repair policy and the value lane is not the identical instruction sequence with derivatives removed. No claim that differentiation itself is free is justified.

Point-only close/wide cases exhibit ~0.23-0.30ms native point-derivative work plus public call overhead; their ~1.5-1.7 ratios should not be conflated with expensive rare-geometry screening. Large-source and saved contact cases remain more expensive. No new optimization was attempted in this measurement task.
