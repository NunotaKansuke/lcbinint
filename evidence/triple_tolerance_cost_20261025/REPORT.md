# Triple: tolerance dependence and work reduction

Direct point kernel; CPU0, single worker, atol=0. Timing excludes coordinate transformation and includes support planning and integration. Baseline is the previous frozen triple_seeded_coverage_20261025 kernel.

## Matched before / after

Nearby-source paired speedup median across 36 conditions: 1.0112x. Contact/grazing median across 64 conditions: 1.0034x. Small differences near 1x are not established speedups.

|case|u|rtol|before ms|after ms|paired speedup|
|---|---:|---:|---:|---:|---:|
|contact|0.0|0.0001|1.7280|1.7039|1.004|
|contact|0.5|0.0001|2.5535|2.5086|0.995|
|contact|0.0|0.001|1.6326|1.6202|1.004|
|contact|0.5|0.001|2.0087|1.9535|1.005|
|regular|0.0|0.0001|0.1598|0.1591|1.040|
|regular|0.5|0.0001|0.1699|0.1767|0.982|
|regular|0.0|0.001|0.1259|0.1246|1.019|
|regular|0.5|0.001|0.1267|0.1274|1.012|

## VBM, same eight fresh coordinates (ms)

|case|u|rtol|algebraic|Singlepoly|Multipoly|Nopoly|
|---|---:|---:|---:|---:|---:|---:|
|regular|0.0|0.001|0.1188|0.1151|0.1630|0.3148|
|regular|0.5|0.001|0.1599|0.1472|0.2172|0.3784|
|regular|0.0|0.0001|0.1739|0.2027|0.3752|0.6068|
|regular|0.5|0.0001|0.1462|0.2067|0.3673|0.6475|
|contact|0.0|0.001|1.6084|0.5921|0.8482|1.8455|
|contact|0.5|0.001|2.2642|11.8339|16.1159|35.0121|
|contact|0.0|0.0001|2.1060|1.2661|1.2741|3.3803|
|contact|0.5|0.0001|2.1810|58.1379|76.6674|168.1549|

## Fixed cost and tolerance

|case|u|rtol|support ms (stage0+stage1 medians)|flux ms|
|---|---:|---:|---:|---:|
|contact|0.0|0.0001|0.9588|0.5967|
|contact|0.5|0.0001|0.8993|1.3013|
|contact|0.0|0.001|0.8956|0.4779|
|contact|0.5|0.001|1.0026|0.7859|
|regular|0.0|0.0001|0.0545|0.0914|
|regular|0.5|0.0001|0.0750|0.1379|
|regular|0.0|0.001|0.0539|0.0694|
|regular|0.5|0.001|0.0516|0.0731|

## Validation

324 direct input/tolerance checks PASS. All main algebraic calls converge and pass requested tolerance and reported-error-plus-reference criterion. Native ctest 17/17 PASS. Additional regular/contact heldout and LD extremes results are saved in their JSON files; public gradient finite differences are saved for both conventions. The tight references use the earlier algebraic implementation family, so this is regression evidence rather than proof that it is physical ground truth. VBM discrepancies alone do not establish which engine is correct.

Known Nopoly nonfinite calls at the original symmetric LD point remain in raw rows and summary. No tolerances or error safety factors were relaxed. No flux-result cache was added.

The large-source contact uniform case still falls short of Singlepoly parity. The remaining main target is the complete two-dimensional event search; binary instead uses its much cheaper one-dimensional support/count structure. This patch does not replace that algorithm. See STRUCTURE.md for source correspondence and historical binary breakdown.
