# Triple gradient recheck

Active checkout HEAD: `f19406aef5096b45e19e642df8ec10db31bba6a6` on `experiment/algebraic_boundary`. The working tree has additional uncommitted edits; source hashes and a hash of the current tracked diff are recorded in `provenance.json`.

## Direct integral gradient versus finite differences

Tested two naturally integrated source disks: contact `(x,y)=(0.10,0.15), rho=0.15` and large contact `(0.12585,0.06379), rho=0.30`; uniform and linear limb darkening (`u=0, 0.5`). The direct single-point `triple_algebraic` API was used, with no light-curve selector, hexadecapole route, or smooth-source shortcut.

All 11 physical API derivatives (source x/y, rho, two independent masses, and six lens-position coordinates) were compared against central finite differences of value-only calls at `rtol=1e-7`, using steps `1e-3, 3e-4, 1e-4`. All 132 plus/minus evaluations (44 derivative rows × 3 step sizes) converged. The largest change between the two smallest FD steps, scaled by `max(1, |FD|)`, was `0.00018`.

| Gradient policy | Requested rtol | Max absolute FD difference | Max relative FD difference for `|FD| >= 0.01` | Reliable/checked |
|---|---:|---:|---:|---:|
|Strict|1e-3|4.28e-05|0.0196%|44/44|
|Strict|1e-4|4.27e-05|0.0196%|44/44|
|Value mesh|1e-3|0.191|36%|0/44|
|Value mesh|1e-4|0.00179|0.396%|0/44|

Strict mode returned `gradient_reliable` and `gradient_precision_checked` for all 44 parameter rows; its finite-difference agreement was within `4.3e-5` absolute. Value-mesh mode intentionally does not claim derivative precision. Its discrepancies are material at `rtol=1e-3`: the large-contact LD `lens0_x` derivative is 36% off, and `source_x` is 9.1% off. At `rtol=1e-4`, the worst relative discrepancy among derivatives above 0.01 is 0.40%. The largest 1e-3 discrepancy was independently rechecked for large-contact LD at value-only `rtol=1e-8` and `1e-9`; both plus/minus values converged and agree across tolerances.

## Added cost

Medians of paired CPU-thread timings in milliseconds; six warmups and twelve timed calls per point/policy, with order rotated and reversed. This is a repeated-call boundary with prepared regular support retained. All eight conditions exceeded the 30% extra-cost target, including value-mesh gradients.

| Source disk | rtol | Uniform value only | Uniform value mesh | Uniform strict | LD value only | LD value mesh | LD strict |
|---|---:|---:|---:|---:|---:|---:|---:|
|contact|0.001|0.617|1.670 (+201%)|3.488 (+494%)|0.646|2.011 (+218%)|10.919 (+1568%)|
|contact|0.0001|0.655|2.242 (+240%)|4.375 (+554%)|0.932|3.211 (+245%)|16.110 (+1713%)|
|large_contact|0.001|0.620|1.104 (+89%)|1.905 (+211%)|0.845|2.377 (+176%)|126.486 (+14731%)|
|large_contact|0.0001|0.894|3.034 (+240%)|3.924 (+357%)|1.493|9.884 (+564%)|168.912 (+11710%)|

The strict gradient remains substantially more expensive; the value-mesh route is faster but its derivatives fail the independent check at the looser tolerance. This confirms both that the derivative arithmetic can agree with finite differences under strict control and that the current cheap gradient path does not yet meet the shared value-only error philosophy. This is bounded evidence for these two geometries, not a universal gradient-accuracy claim.

## Public API regression checks

`triple_public_api`, `triple_panel`, `triple_integrator`, and `triple_smooth` passed (4/4). Separate public `LightCurve` finite-difference sweeps passed for both `vbm` and `standard` parameterizations (10 trajectory parameters each). The C++ build and CTest output are in `build.log` and `ctest.log`; raw direct timings and finite differences are in `cost.json`, `finite-difference.json`, and `fd-high-precision.json`.
