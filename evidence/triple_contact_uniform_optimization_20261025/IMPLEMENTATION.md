# Uniform domains and contact discovery cost

The baseline is the preceding seed/LD optimization (triple_seed_ld_optimization_20261024), with its kernel.so and point81 preserved. No new worktree, commit or backend-default change.

## Uniform source

The certified per-image domain decomposition was selected only for nonzero limb darkening. Uniform sources now use the same proof-gated decomposition at rtol >= 1e-4. Domain selection and the common adaptive flux/error controller are shared; uniform angular lengths remain analytic, while LD retains its own weighted quadrature. Values still execute no parameter derivative work. The requested angular endpoint tolerance is restored before each domain so that an automatically adjusted uniform budget cannot leak from a previous component. Unsupported, ambiguous and crossing configurations retain the whole-domain route.

## Global contact discovery

1. Dispatch the midpoint, 7/16 and general de Casteljau weights once per tensor split, rather than at each triangle operation. A parent-hull check below DBL_MAX/4 makes the midpoint sums comfortably finite for degree at most eight, including outward padding.
2. At a guarded midpoint, lower and upper interval endpoints are independent SSE2 lanes on x86. The same integer IEEE neighbour operation rounds both outward, including signed zero and subnormals. Other targets use a scalar implementation. No new CPU requirement or global floating-point mode is introduced. Broad/extreme tensors retain general interval arithmetic.
3. For general weights in [0,1], interpolate endpoints as a + f*(b-a). For lower endpoints, round b.lo-a.lo downward, choose the lower or upper f endpoint according to its sign, and round the product and sum downward. The upper endpoint follows the converse. This retains correlation between f and 1-f. Out-of-range weights and nonfinite differences use the original general interval expression.
4. A first-difference hull does not require a full derivative tensor. Form the extrema of rounded endpoint differences, then round those extrema outward once. Materialize higher derivative tensors only if the existing local Krawczyk test needs them.
5. Remove speculative expansion of already proved unique-root boxes. It commonly failed immediately, paid another full physical-jet proof, and could cause arbitrary tensor restrictions. The original proved box remains valid, and all uncovered regions retain the complete global search.

The global two-chart domain, exclusion/uniqueness criteria, local double/quad fallback, final event refinement, flux tolerance and error-controller policy are retained. Search cost and interval widths can change; this does not turn a numerical flux estimate into a rigorous global error bound.

## Rejected experiments

Previous event positions were tried as Newton proposals for new-source uniqueness proofs, with full global coverage retained outside newly certified regions. Reproof and restriction overhead outweighed the saved search in the tested contact workload; the feature was removed. Source snapshots and timing data are preserved as *seeded-trial*. Broader Krawczyk tests and altered radial split biases also failed to give a useful gain. No event/flux result caching was added.

## Tests

Extend existing component tests to uniform and LD coefficients 0.5 and 1, comparing convergence and combined reported errors with unsplit integration. Uniform uses analytic angular lengths and has zero value samples in both routes, so a value-sample-count reduction is not a valid uniform performance assertion; measure runtime separately. Retain the LD sample-reduction assertion. Extend the independent quad coefficient checks to general interval weights, subnormal and near-overflow coefficients, and raw first-difference hull bounds. Run the scalar midpoint fallback separately with SSE2 selection disabled.
