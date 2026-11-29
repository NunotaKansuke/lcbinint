# Discriminant count route retained for algebraic boundary integration

The user requested retention for the algebraic backend after the lattice-seed
optimization failed its coarse-coverage and total-speed objectives. This note
preserves the reusable count implementation; it does not claim an algebraic
integration or speedup has been demonstrated.

## Source inspection

Reference branch `eco-system/algebraic-boundary-performance` at `cc5e55d` uses
`FiniteSourceMagnifier::algebraic_boundary_deep_solve` to build seeds via
`augmented_image_seeds`, then supplies seed positions to `algebraic_boundary.cpp`.
Its active radial-band discovery checks seed radii and continuous algebraic
boundary intervals, rather than relying on connectivity of a sampled cell grid.
The coarse Cartesian/polar fragmentation counterexamples therefore do not
transfer directly to this backend. Source-domain coverage and radial-band
completeness still have to be checked when changing its seed construction.

## Retained API and intended use

`binary_image_count_caustic_filter(s,q,source)` is the inexpensive count-only
entry point. A definite result supplies 3/5 images, not positions. `image_count
== -1` requests a local fallback. Existing APIs for fuller discriminant and
rounded-geometry evaluation remain available.

Intended algebraic integration:

1. Preserve caustic extrema, probe directions and historical support traversal.
2. Replace quintic solves needed only for counts with the cheap count filter.
3. Solve selected representatives where actual image positions are required.
4. Keep centre and representative roots; an uncertain probe adds its own
   solve without restarting the epoch or discarding earlier results.
5. Preserve algebraic active-band discovery and integration acceptance checks.

Do not equate equal counts at separated probes with identical source domains.
Do not import coarse-grid repair, all-probe Newton transport, or whole-curve
coverage audits as requirements of this count substitution. The current
endpoint representative selection is an experimental candidate, not an accepted
algebraic seed policy. Reusing the count API and accepting that policy are
separate decisions.

## Preservation and evidence

Immutable source copies, generated caustic factor, arithmetic dependencies,
derivation scripts, exact factor input, existing unit checks and SHA256 manifest:
`tests/diagnostics/results/recal2026/discriminant-algebraic-handoff-20261012-v1/`.
The original implementations remain in the current development checkout and its
CMake source list. No other worktree was modified and no commit was made.

Prior count-versus-root audits are recorded in `discriminant-filter-report.md`
and `caustic-factor-and-continuation-report.md`. The latest seed comparison is
`seed-extrema-count-representatives-report.md`; its lattice discrepancies and
root percentages are not algebraic timing or correctness evidence.

Pending: integrate in the intended algebraic checkout, pair magnification and
acceptance against its unchanged seed construction, and measure changing
geometry total time including count evaluation and required representative roots.

## Aggressively reduced seed variant also retained

For algebraic integration, retain the earlier minimal sampled-arc route as a
separate candidate rather than starting only from the later endpoint/rooted
representative experiment. This is the version before mandatory representatives
were added to every arc/count or extremum/direction group.

Its seed construction is:

- Reuse solved centre images.
- Keep one interior critical-image point per sampled inside critical arc.
- Preserve the historical caustic-extrema support traversal.
- On a represented sampled arc, a definite cheap discriminant count replaces
  the probe's quintic solve entirely. No image positions are computed there.
- An uncovered arc or uncertain count roots just that probe, retaining all
  earlier centre/critical seeds and resolved counts.
- No all-probe Newton transport, continuous whole-curve audit, or full-grid
  repair is required by this runtime route.

Preserved separately at:
`tests/diagnostics/results/recal2026/discriminant-algebraic-minimal-seeds-20261012-v1/`.
It contains the original source tree snapshot, compiled native module, original
source manifest and unit log, matched high-resolution summary, and a directly
extractable `minimal-seed-selector.cpp.inc` containing the original
`append_critical_arc_seeds` implementation. All original source-manifest hashes
were checked before copying. The extract depends on surrounding mapper/probe
helpers and is an integration fragment, not a standalone compilation unit.

Origin: `seed-cost-fresh-repeats-final-20261012-v1`, native SHA256
`204aedd9cec21afee168e800e126ebd7caa6d4c492d28c08eaae36a35ce9c54d`.
Original development flags were `LCBININT_REPRESENTATIVE_PROBES=critical-seeds`
and `LCBININT_CAUSTIC_FACTOR=1`; importing the archived implementation, rather
than setting these flags on the latest source, is necessary to select that old
algorithm. The latest source uses the different endpoint policy.

Its matched nbin 256/512 validation had 192 pairs and no failures, with additional
support quintics 4416 -> 626 per grid (14.2%). This percentage excludes centre
and critical-curve solves and is not a total runtime speedup. Its coarse-grid
coverage failure remains recorded in the earlier reports. Algebraic active-band
and source-component coverage have not yet been checked. “Minimal” names the
aggressive prototype; no globally minimal seed count is proven.

The archived variant is the principal aggressive candidate to evaluate for
algebraic, while the later extrema/direction endpoint selector remains a separate
comparison candidate. Neither is silently promoted to an algebraic default.
