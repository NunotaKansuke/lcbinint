# Profile-driven ordinary-case optimization

## Evidence before changing the code

`profile` is a debug-symbol build of the direct point kernel, with a persistent PreparedRegularSupport and small source-position changes inside a fixed geometry. It evaluates 10000 ordinary uniform points at rtol=1e-3 on CPU0; all converge. Linux perf samples user cycles with DWARF call chains. Source-frame construction, a few warmup calls, and loop bookkeeping are included in this diagnostic. These samples are not the final performance benchmark.

The baseline ordinary/uniform profile attributed 15.65% of leaf samples to __hypot_finite and 3.13% to its wrapper. The generic interval Jet multiplication alone accounted for 10.97%, with additional interval operations elsewhere. This showed substantial common support/proof work rather than angular flux sampling: uniform sources have no interior angular samples.

## Adopted changes

1. Complex magnitudes in regular_support use sqrt(re²+im²) only when the squared norm is finite and at least 32 times binary64's smallest normal value. Outside that range, the incumbent scaled complex abs/hypot remains the fallback. Scalar abs operations keep their old implementation. The ordinary-range roundoff is bounded by a few ulps; the planner's existing eps=1024*epsilon margins are not reduced. Newton image proposals now compute their step length once rather than twice.
2. Double-interval event proofs use the existing analytic Ray::event_jet expression, already independently tested at promoted corners. The same expression was previously selected only for scalar double proposals. It reuses the inverse lens distances and their powers rather than propagating a generic product-rule Jet through every operation. Mathematical F, F_R, F_t, F_Rt, and F_tt are unchanged; the interval enclosures differ because dependencies and operation counts differ. Nonpositive denominators still refuse safely, and quad/other scalar types retain the incumbent generic expression. Global support discovery, root counts, disjointness, local precision fallback, and requested flux tolerances are unchanged.

The angle quadrature, radial controller, parameter derivative calculations, and all earlier validated cache/refinement improvements are retained. These changes introduce no new quad tier or flux-result cache.

## Independent checks

The new magnitude unit compares 24022 finite cases against independent quad sqrt(re²+im²), including subnormal and overflow-fallback inputs, with a four-epsilon relative plus subnormal floor bound. Infinity/NaN behavior is compared with the incumbent operation. Existing physical tests retain independent generic promoted event-jet centres and corners, including all derivative components. Full native 21 and selected Debug physical/integrator/magnitude tests are required, along with direct points, heldout/contact/LD/public and both derivative conventions.

## After profile and timing limits

The ordinary/uniform diagnostic dropped from about 3.965 billion sampled cycles / 1.236 seconds to 2.790 billion / 0.872 seconds for the same 10000 calls and displayed checksum. The after profile no longer lists hypot or generic interval Jet multiplication among the >=1% leaf symbols; image-ball and interval complex operations are now prominent. The profiling binaries, raw perf data and reports are preserved. Later perf recordings disable build-id cache updates.

Final speed claims instead use non-profiled C++ timers in matched before/current persistent workers, CPU0, one active numerical worker, atol=0, rtol=1e-3/1e-4. Nearby points and exact contact/grazing protocols are separate. VBM Singlepoly/Multipoly/Nopoly use identical inputs and tolerances. Cold prepared-state measurements remain separate. Source transformation, Python dispatch and compilation are outside those final timers.

The early standalone fast-magnitude and interval-Ray screens used pre-final linked objects and are exploratory, not isolated causal speed factors. Only the final rebuilt joint implementation is accepted for timing claims. No acceptance threshold or safety factor was loosened.
