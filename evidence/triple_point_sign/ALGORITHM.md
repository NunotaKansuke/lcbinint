# Cached polynomial endpoint signs

## Purpose and invariant

A continued angular root is accepted by the incumbent planner when disjoint, opposite-sign endpoint brackets supply the already-certified number of roots in an event-free radial band. The expensive common work was evaluating the full physical lens expression with outward intervals at each endpoint.

The boundary sextic P(t;R) has the sign of the physical boundary expression after multiplying by a positive denominator. The new filter constructs its coefficients as polynomials in R once per query, evaluates those coefficients once per radial workspace, and uses short Horner evaluations at the represented bracket endpoints. Coefficients and Horner arithmetic carry conservative absolute error radii. A sign is accepted only when the centre magnitude exceeds its error radius. An ambiguous endpoint uses the incumbent physical interval evaluation; the other endpoint's successful sign is retained. Root counts, disjointness, bracket width, environment checks, and all other acceptance gates are unchanged.

Before polynomial signs are used, outward interval comparisons of R² with a² and bx²+by² certify that the complete radius circle contains no non-primary lens pole. R>0 is already required. Thus the cleared denominator is strictly positive and continuity is preserved. A coefficient cache is used only with an exact match of all eight geometry fields.

The cache is lazy: it is built after 64 nonempty continuation requests. Existing radius samples and proofs remain in place. Short regular queries therefore avoid this construction cost. The threshold is an amortization heuristic, not a physical acceptance criterion.

## Precision

Ordinary endpoint budgets use binary64 coefficient/error arithmetic. For endpoint_tolerance below 1e-10, the candidate uses hardware long double with 64-bit significand, if available. The micro-ablation found 560/640 successful double signs versus 640/640 wide signs on tested near-root points. This tier forms/evaluates coefficient enclosures only; it does not introduce quad integration or parameter derivatives. Unsupported wide platforms use the incumbent physical proof for strict endpoints. Uncertain or nonfinite arithmetic always falls back.

The original physical/interval evaluator, global angular solver, and local quad fallback remain available. Parameter-gradient workspaces do not invoke this new filter.

## Rejected direct error-ball evaluator

point_enclosure.hpp / point_enclosure.cpp instantiate the physical expression itself with error-ball arithmetic and a derived reciprocal bound. 38000 enclosure/sign checks passed, but 100000 endpoint evaluations took about 0.047 s versus 0.031 s for the incumbent interval evaluator. The existing outward-neighbour arithmetic was already efficient. This direct substitution is not production code.

## Validation and performance status

The integrated double and mixed-precision candidates each passed the 324 direct-input matrix. Final validation additionally exercises coefficient enclosures and signs against independent quad outward interval physical evaluation, including near-root points. Full native/Debug/public/heldout/gradient and matched VBM comparisons are run by verify-final.sh. Screening numbers in screen-integrated.log / screen-wide.log are not the final performance table. The baseline is the previously accepted triple_angular_adaptation kernel, which already includes local angular work allocation and fixed-radius sample evaluation.
