# Seed runtime: local checks, not whole-curve certification

追加の高解像度・配置変更・unit検証は [seed-local-runtime-validation-report.md](seed-local-runtime-validation-report.md) を参照。受理範囲は十分なnbinでのseed置換の一致に限定する。

2026-10-12. Supersedes the runtime recommendation in
[seed-coverage-guarantee-and-polar-cost-report.md](seed-coverage-guarantee-and-polar-cost-report.md).

## Decision

Use the existing fast `critical-seeds` path as the development runtime. Do not
require the new continuous-curve certificate to substitute a definite
image-count discriminant for a historical probe root solve. Do not require
Krawczyk recertification of ordinary centre images solely for this substitution.
The historical root path itself did not prove completeness between sampled
caustic segments. Making the replacement meet a stronger contract was unnecessary.

Keep whole-curve Rouché/cluster enclosures, centre Krawczyk checks and global
lattice scans as explicit diagnostics. They are useful evidence but are not
prerequisites for the runtime path or the next area-error investigation.
`support_proven` on the sampled path remains the existing support-traversal
acceptance status, not a continuous-coverage theorem or area-error certificate.

## Runtime obligations retained

1. Obtain centre images once, using genuine centre metadata where available.
2. Reuse the critical positions already produced by the ordinary caustic builder.
3. For each sampled inside critical arc, retain one interior seed. Keep the cheap
   enclosed lens-map check that the representative is genuinely inside the disk.
4. Preserve the existing extrema/probe traversal. Only a locally represented arc
   may replace its probe roots by definite discriminant counts. Equal counts alone
   do not establish image-component identity across arbitrary probes.
5. For ambiguous counts, missing local arc coverage or missing representative
   positions, solve only that probe and append its images. Retain previous seeds,
   resolved counts and traversal work. Do not replay the whole ring or epoch.
6. Match Polar frontier reachability to its eight-neighbour component grouping.
   This correction now activates directly for `critical-seeds`; no full-coverage
   certificate flag is needed.

## Controls

Runtime: `LCBININT_REPRESENTATIVE_PROBES=critical-seeds`; use the existing caustic
factor and geometry-grid settings used in the paired diagnostics. Leave
`LCBININT_SEED_FULL_COVERAGE_AUDIT`, `LCBININT_CRITICAL_SUPPORT_CERTIFICATE`,
`LCBININT_SEED_LATTICE_CERTIFICATE` and per-grid coverage flags unset.

`LCBININT_SEED_FULL_COVERAGE_AUDIT=1` explicitly selects the stronger continuous
certificate path. The old `LCBININT_CRITICAL_SUPPORT_CERTIFICATE` flag remains an
alias to reproduce historical runs. Setting either deliberately incurs the old
additional audit cost; renaming the flag does not make that computation cheaper.

The previous fast path was already available without the strict flag. The actual
runtime correction in this revision is removing its dependence on that flag for
Polar diagonal reachability. The proof code is retained, not deleted or silently
weakened. No default route is promoted.

## Acceptance and scope

Measure changing-s inputs, cold geometries and the known Polar diagonal omission;
compare against dense historical seeds and record zero continuous-audit calls in
the runtime. Use the existing scientific diagnostics rather than a new test
framework. A numerical comparison does not prove arbitrary-source completeness.
The old approximately 2.3-fold changing-geometry audit penalty must not be charged
as an unavoidable cost of discriminant substitution.

## Measured revision result

Native SHA256: `e8bfa306fea313193c8880fc9eebbd2553ae9a978c6c49f4876de067484a88fb`. Release build completed;
`git diff --check` passed. One BLAS/OpenMP thread; serial paired processes.

- Eight Polar original/reflected cases, nbin16/64: reduced runtime agrees exactly
  with dense historical seeds in magnification and the saved lattice fingerprint;
  zero global repair cells and zero full continuous-certificate calls.
- 144 runtime calls across cold, short warm and changing-s workloads: zero full
  continuous-certificate calls. Paired audit-mode values agree to 2.01e-16 or
  better. In changing-s measurements runtime total was 0.092391 s, versus
  0.209072 s for the explicitly requested full audit (55.8% less elapsed time).
  This measures removing an extra audit, not a new speedup over the already fast
  reduced route.
- Previous reduced-route changing-s pilot was 0.091782 s; current 0.092391 s
  on identical saved inputs (about 0.7% higher). No confidence interval: this
  supports no evident large regression, not a precise subpercent speed claim.

Artifacts: `seed-local-runtime-polar-20261012-v1` and
`seed-local-runtime-cost-20261012-v1` under the usual recal2026 results directory.
The cost diagnostic explicitly invokes both runtime and full audit in separate
processes; the audit remains expensive by design and is not enabled by runtime.
