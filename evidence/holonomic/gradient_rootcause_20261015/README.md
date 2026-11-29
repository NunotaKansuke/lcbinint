# Gradient root cause: close radial discriminant pair

Checkout: /rogue1_8/nunota/lcbinint/experiments/algebraic_boundary
Branch experiment/algebraic_boundary; HEAD b31db3b3be16f9c573dc81d9c87775a045a4aacc plus existing uncommitted changes.
Historical notebook case: s=.6, q_input=1e-4 (internal q=10000), rho=.05,
t0=0, tE=10, u0=-1e-5, alpha=.5, limb=.5. Value atol=rtol=1e-3.

## Observed structural cause

Full D14 roots, used only as a diagnostic oracle, reveal a close radial pair:

|t|center R|imaginary distance / real half-width|type|
|---|---|---|---|
|-.7|1.5557357009448847|2.1403149174982112e-5|complex conjugate|
|-.696|1.5556029154620261|1.157287450226363e-5|two real folds|
|+.78|1.6186192941468882|3.904630860170436e-6|complex conjugate|

The seeded topology omits both real events at -.696 (R=1.55559134258752381,
1.55561448833652808). Compare panels.tsv.events and global_panels.tsv.events.
Even 256 Gaussian samples per accepted panel do not detect their crossing-count
change. The complex cases have no real count transition to discover.

At a generic near-double-root, squared angular root separation has local form
v=C*((R-Rc)^2+eta). Arc width scales as sqrt(v), while its parameter derivative
contains 1/sqrt(v). Thus a small contribution to magnification can contain a
sharp gradient feature that a value-only error estimate does not resolve.
This normal-form explanation is an interpretation supported by the controlled
mapping experiment below; it is not a globally proved error bound.

## Controlled intervention

Freeze the value-accepted mesh at atol=rtol=1e-3. Replay gradients on it.
Tightening inner angular/endpoint tolerance from the original to 1e-12/1e-11
barely changes the large error. Increasing ordinary radial Gaussian order
causes large oscillations instead. LD=0 exhibits the same or larger problem,
so limb-darkening quadrature alone is not the root cause.

For complex pairs, use oracle Rc,b and R=Rc+b*sinh(y), including its Jacobian,
on the containing occupied support component. This flattens the canonical
1/sqrt((R-Rc)^2+b^2) singular shape. Existing material velocities are retained;
the transformation is an integration reparameterization, not an added gradient
error criterion. The oracle lookup is diagnostic only, never a production fix.

|t|adopted production u0 gradient|oracle map GL64|independent VBM FD|
|---|---|---|---|
|-.7|-5.78822|.39324649|.3932103|
|+.78|4.42058|.43194826|.4319976|

All GL64 nodes in these two seeded oracle runs are reliable. They do not
change the accepted production value mesh. This is causal evidence for radial
geometry resolution as the main error source at these epochs.

At -.696 the map alone fails because topology still omits two real folds.
Full D14 topology with ordinary GL128 gives u0=.39435097, s=.00750140,
compared with VBM FD .39432378,.00750906 (no invalid nodes).
Full D14 coarse evaluation by itself does not fix the gradients; both topology
coverage and suitable integration are necessary.

## Limits and next implementation

These are three controlled epochs, not a general certification or a matched
speed benchmark. Oracle mapping is not monotonic in order: higher orders can
hit endpoint/root conditioning limits; some full-D14 GL256 runs contain an
invalid node and must not be used as references. Native strict-tolerance FD
has nonconverged flags; independent VBM step studies are the reference here.

A mathematically grounded next step is to locate the near-double-root using
existing critical-image/root information, cover both real and complex cases,
and integrate its quadratic normal form analytically or with a regularizing
map. Verify coverage with local algebraic/count witnesses. This uses geometry,
not measured gradient error, to place cuts and choose coordinates. Measure its
cost before adoption; running full D14 per epoch is not assumed cheap.
After subtracting the singular term, integrate the smoother residual on the
existing value mesh. Exact local-root coefficients and stable endpoint limits
are still to be derived and implemented. No production code was changed in
this root-cause investigation.

## Artifacts

summary.csv aggregates all panel logs, including invalid-node counts.
branchpoints.cpp / branchpoints.tsv / branchpoint_model.json record D14 roots.
prepare.py and run.sh build and run the normal seeded diagnostic.
prepare_asinh.py generates diagnose_asinh.inc with the explicitly case-specific
oracle constants. Set LCBININT_BRANCH_MAP=1 for the oracle mapping; without it
the diagnostic remains the normal-map replay. global_probe.cpp switches to
full D14 topology. Native builds and compiler scratch are project-local.
Full replay also varies LD in {0,.5,1}, inner tolerance, and n in {32,64,128,256}.
