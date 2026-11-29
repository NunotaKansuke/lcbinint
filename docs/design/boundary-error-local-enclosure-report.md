# Single-grid boundary error work (2026-10-12)

## Implemented

Cartesian scans now supply the already evaluated second interior nodes to the
Bennett boundary diagnostics. The diagnostics no longer evaluate those nodes
again. Each run optionally retains boundary fractions and model residuals;
the diagnostic trace exposes them with the actual lattice spacing and level.
The default path does not allocate boundary diagnostic records.

The outer-coordinate indicator uses second differences of the existing row
integrals, including the adjacent zero rows, with the midpoint coefficient
1/24. No repeated fill or Richardson acceptance criterion is introduced.

## Indicator evidence

`tests/diagnostics/results/recal2026/boundary-indicator-20261012-v2/`
contains 80 paired coarse Cartesian evaluations (five geometries, four source
positions, two brightness profiles, nbin 16/64). Existing component refinement
was disabled on both sides to isolate the coarse grid. Independent VBM
references were computed at tolerances 1e-7 and 1e-8; maximum reference change
was 3.77e-7. All paired native magnifications were identical, with zero extra
lens-map queries and 96,268 reused second-node evaluations.

Bennett model residual alone is identically zero for uniform brightness and
cannot describe geometric integration error. Adding the outer indicator
covered 15/20 and 19/20 uniform-source errors at nbin 16 and 64 respectively;
all 40 limb-darkened errors were covered. Worst uniform-source actual-error
ratios were 1.85 and 1.10. Therefore this is a useful diagnostic, **not an
acceptance bound**. The single short timing trial showed about 6.6% diagnostic
overhead; it is not a stable production performance measurement.

## Validated local limb position

`binary_boundary_enclosure.hpp` implements an experimental horizontal-edge
certificate using outward-rounded intervals. It treats the supplied binary64
inputs as exact real numbers, constructs the masses with interval arithmetic,
and evaluates g(t)=|lens_map(z(t))-source|^2-rho^2.

Strict inside/outside endpoint signs prove existence. A strictly positive
interval derivative on the entire segment proves uniqueness. Up to six
interval Newton contractions then enclose the unique boundary fraction,
starting with the fraction already computed by the fill. A failed check
returns unresolved. No full calculation is restarted.

This assumes ordinary IEEE arithmetic, round-to-nearest, gradual underflow,
and no fast-math, as does the existing interval helper. Pole-containing or
nonmonotone segments are not accepted.

`tests/diagnostics/results/recal2026/boundary-enclosure-20261012-v1/`
contains 5,450 segments: 1,084 independent scan segments and 4,366 edges from
actual nbin=16 fill traces. 5,432 were certified; 18 remained unresolved.
Independent 70-digit evaluation confirmed the enclosing endpoint signs for
every accepted segment, with zero violations. Aggregate proof-call time was
0.0404 s including Python call overhead. This is an audit of recorded edges,
not timing of an integrated production error estimator. The native SHA and
source snapshot are retained in the artifact manifest. Release build and
diff whitespace check passed; no software test suite was run.

## Remaining work and acceptance limits

The proof currently certifies **local boundary position only**. It does not
certify the full two-dimensional area, all boundary components, or the
brightness quadrature remainder. Default nbin and tolerance acceptance remain
unchanged. The outer second-difference indicator remains uncalibrated.

The next meaningful step is to bound row-integral curvature using implicit
boundary derivatives on certified tubes, and assign unresolved turning/endcap
cells a conservative local area budget. Only those cells should receive extra
work, retaining the accepted rows, seeds and boundary enclosures. This is
required before decreasing nbin under a mathematically justified acceptance
rule; an empirical safety factor on the present indicator is insufficient.
