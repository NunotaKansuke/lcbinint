# Computed candidates and reliability

For physical, supported inputs, a numerical value or derivative estimate is
distinct from a convergence, support-coverage, topology or precision certificate.
An unsuccessful certificate must not replace a computed candidate with NaN,
infinity or a zero sentinel.

This applies to the native algebraic value/tangent API, tangent frontier
geometry screens, fixed Gaussian tangent replay, JAX finite-source dispatch,
planned evaluation, and source-plane quadrature.

- Return the computed value and derivative candidate when available.
- Preserve false support/convergence/reliability flags and unbounded errors.
- If an optional refinement or alternate chart fails, retain the incumbent.
- Prepared radial support failure must not export an uncomputed zero. Integrate
  the full classified radial domain on the regular chart with tangent evaluation;
  if no finite candidate is obtained, retry the seeded regular frontier without
  the failed prepared support plan.
  Keep the original tolerances and false certification flags. Rebuilding seeds
  must not overwrite a finite incumbent with a failed retry's default fields.
- A failed Gaussian replay must not publish a partial-domain derivative or
  replace the incumbent with NaN. Reintegrate the full partition with tangent
  evaluation enabled; retain the original primal estimate and flag the tangent
  uncertified.
- Do not convert actual nonfinite arithmetic into zero or claim a missing
  estimate is a computed candidate.
- A matching number of angular endpoints does not certify their physical
  intervals. Thin tangent replay checks an interior point using the physical
  lens equation before accepting ordinary arcs. If the interval is outside
  the source, reconstruct its endpoints from the physical binary128 polynomial
  with Sturm isolation. This repairs geometry rather than clipping negative
  phi or replacing the missing contribution with zero.
- A positive interior does not certify endpoints. Thin-geometry endpoint
  polishing limits Newton steps to the supplied arc width, checks total
  displacement, entering/leaving orientation and the physical root residual
  at angular roundoff. Failed polishing triggers physical-root recovery;
  its results are reused rather than recomputed downstream. Precise tangent
  nodes also reclassify inherited crossing counts, not just dynamic cells.

Scalar convenience APIs return the numerical candidate. For acceptance decisions,
inspect the result-bearing APIs and their support, root-failure, convergence and
gradient-validity fields. A finite number alone is not a precision certificate.

NaN remains meaningful for genuinely invalid physical inputs, unsupported
operations for which no candidate was computed, unavailable diagnostic quantities,
and inactive storage slots that are overwritten before use. Internal primitive
failures may signal that no complete candidate exists to trigger a different
integration route. Those are not permission to discard a computed finite
candidate solely because its certificate failed.

The scalar and tangent radial controllers must estimate every active integration
panel before reporting a full-domain result. An unvisited panel's default zero
is not an estimate. A resource budget without any complete candidate is a
distinct failure, not an invitation to fabricate numerical output.

Value convergence alone does not settle a derivative integral. Default tangent
replay evaluates every active panel, including unsplit value panels, with a fixed
64-point Gaussian rule. Lower-order rules are retried only on evaluation failure,
not on a gradient-error comparison. Gradient tolerances do not control this
default replay, and its derivatives remain uncertified. Experimental gradient
adaptation is opt-in. Never substitute an unvisited panel's default fields.

Thin-image boundary residuals, endpoint tangents and direct linear-limb-darkening
angular derivatives use the same higher-precision physical lens equation. This
avoids taking an implicit derivative of rounded quartic coefficients at endpoints
that were polished against a different numerical representation.

Endpoint motion uses the same physical lens equation and retained radial low part
as endpoint evaluation. Evaluate both endpoints independently so one failure
cannot erase the other endpoint's computed motion. Coordinate motion is applied
only during tangent replay, not to the primal controller's acceptance decisions.
Physical support-edge terms vanish; internal partition-edge terms cancel for a
continuous coordinate velocity over the complete domain.

Thin-image replay instead uses COM-fixed image-plane derivatives as described
in `com-tangent-transport.md`. It removes a zero-integral translation before
quadrature, rather than cancelling large translation contributions afterward.
The primal value, requested tolerances, support flags, and finite-candidate
policy are unchanged. This is not a derivative-error certificate.
