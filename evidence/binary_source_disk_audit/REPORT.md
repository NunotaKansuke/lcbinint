# Binary source-disk versus algebraic integral audit

## Scope and result

Direct finite-source integrators, with point/hex approximation routing bypassed. Both value and gradient routes control primal error only. This compares existing algebraic value, existing fused algebraic gradients (source repair callback disabled), existing source-disk gradients, and a diagnostic source-disk value-only specialization. No production code/default was changed.

Among 20 eligible smooth conditions, the diagnostic source-disk value-only route is faster than existing algebraic value in 2, both tiny-source LD. Source-disk gradients are faster than forced fused radial gradients on these smooth cases, but that is a different question from value-only method superiority. The contact fixture rejects source-disk integration. This does not support a blanket claim that ordinary source-plane averaging is faster than algebraic/contour methods.

## Protocol

Lens geometry fixed within each query group; separate finite/point/workspace objects per route; CPU0 pinned; alternating route order; 4 warmups plus all 16 timed samples; thread CPU and wall recorded. Timing includes per-source seeding/support or caustic-clearance work and the integral. First call for each object is also saved, but shared static rules/covers can have been initialized already, so it is not complete fresh-process latency. Inputs use primary-frame source X,Y and p.xs=X-q*s/(1+q) for COM calls. atol=0, rtol=1e-3/1e-4, uniform and linear LD u=.5. No VBM speed comparison is made; VBM is used only as a separate value reference.

Mode 0 uses the normal production source-disk gate (near axis or cancellation-prone and rho < clearance/32). Mode 1 uses the existing repair gate (rho < clearance), allowing more smooth disks. The ordinary/equal/planet rows below are deliberate calls through this repair gate; the normal production source-disk entrance would reject them. Mode 2 calls epoch_fused_gradient with no source-disk repair callback. Mode 3 calls epoch_seeded_radial_frontier_value with GradientPolicy::None. Mode 4 is an audit overlay which preserves the exact source-disk primal arithmetic, quadrature and stop rule while skipping point-image derivative computation. It still has the surrounding zero-gradient bookkeeping and is not a fully optimized new production value backend. Its gradient output is explicitly invalid.

## Matched CPU medians (ms)

| Case | X | Y | rho | q | s | rtol | limb | Algebraic value | Source disk value (audit) | Algebraic gradient | Source disk gradient (repair gate) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| axis | 2 | 0 | 0.02 | 0.1 | 1 | 0.001 | 0 | 0.0414 | 0.1261 | 0.3808 | 0.1901 |
| axis | 2 | 0 | 0.02 | 0.1 | 1 | 0.0001 | 0 | 0.0441 | 0.1256 | 0.4362 | 0.2157 |
| axis | 2 | 0 | 0.02 | 0.1 | 1 | 0.001 | 0.5 | 0.0383 | 0.0992 | 0.6112 | 0.1696 |
| axis | 2 | 0 | 0.02 | 0.1 | 1 | 0.0001 | 0.5 | 0.0513 | 0.1290 | 0.7889 | 0.2188 |
| tiny | 0.5 | 0.4 | 0.0001 | 0.1 | 1 | 0.001 | 0 | 0.0793 | 0.0898 | 5.5292 | 0.1543 |
| tiny | 0.5 | 0.4 | 0.0001 | 0.1 | 1 | 0.0001 | 0 | 0.0870 | 0.0973 | 6.1200 | 0.1593 |
| tiny | 0.5 | 0.4 | 0.0001 | 0.1 | 1 | 0.001 | 0.5 | 0.1528 | 0.1240 | 9.6792 | 0.2158 |
| tiny | 0.5 | 0.4 | 0.0001 | 0.1 | 1 | 0.0001 | 0.5 | 0.1535 | 0.1242 | 9.7594 | 0.2185 |
| ordinary | 0.5 | 0.4 | 0.03 | 0.1 | 1 | 0.001 | 0 | 0.0496 | 0.1394 | 0.4577 | 0.2352 |
| ordinary | 0.5 | 0.4 | 0.03 | 0.1 | 1 | 0.0001 | 0 | 0.0502 | 0.1402 | 0.4634 | 0.2362 |
| ordinary | 0.5 | 0.4 | 0.03 | 0.1 | 1 | 0.001 | 0.5 | 0.0543 | 0.1367 | 0.6417 | 0.2326 |
| ordinary | 0.5 | 0.4 | 0.03 | 0.1 | 1 | 0.0001 | 0.5 | 0.0555 | 0.1394 | 0.6502 | 0.2316 |
| equal | 0.5 | 0.4 | 0.03 | 1 | 1 | 0.001 | 0 | 0.0884 | 0.1680 | 0.8126 | 0.3278 |
| equal | 0.5 | 0.4 | 0.03 | 1 | 1 | 0.0001 | 0 | 0.0845 | 0.1613 | 0.7842 | 0.3091 |
| equal | 0.5 | 0.4 | 0.03 | 1 | 1 | 0.001 | 0.5 | 0.0912 | 0.1612 | 0.9993 | 0.3144 |
| equal | 0.5 | 0.4 | 0.03 | 1 | 1 | 0.0001 | 0.5 | 0.0913 | 0.1603 | 1.0041 | 0.3165 |
| planet | 0.1 | 0.2 | 0.03 | 0.001 | 1.2 | 0.001 | 0 | 0.0487 | 0.1454 | 0.4758 | 0.2416 |
| planet | 0.1 | 0.2 | 0.03 | 0.001 | 1.2 | 0.0001 | 0 | 0.0489 | 0.1452 | 0.4758 | 0.2414 |
| planet | 0.1 | 0.2 | 0.03 | 0.001 | 1.2 | 0.001 | 0.5 | 0.0456 | 0.1229 | 0.6637 | 0.2241 |
| planet | 0.1 | 0.2 | 0.03 | 0.001 | 1.2 | 0.0001 | 0.5 | 0.0539 | 0.1448 | 0.7421 | 0.2410 |
| contact | 0.2 | 0.1 | 0.2 | 0.1 | 1 | 0.001 | 0 | 0.7216 | ineligible | 3.6649 | ineligible |
| contact | 0.2 | 0.1 | 0.2 | 0.1 | 1 | 0.0001 | 0 | 0.7070 | ineligible | 3.5681 | ineligible |
| contact | 0.2 | 0.1 | 0.2 | 0.1 | 1 | 0.001 | 0.5 | 0.7302 | ineligible | 4.4023 | ineligible |
| contact | 0.2 | 0.1 | 0.2 | 0.1 | 1 | 0.0001 | 0.5 | 1.0097 | ineligible | 5.2250 | ineligible |

The very large forced radial gradient cost for the tiny source is one reason the production smooth-coordinate route exists. These forced-integrator results must not be presented as normal public light-curve gradient overhead: normal APIs may use point/hex approximations or the smooth gradient route before reaching this forced path.

## Numerical checks

For all 20 eligible conditions, source value-only and source gradients produce bitwise identical primal values/error estimates and identical point counts (80 source point samples). All mode-4 derivative outputs are zero placeholders and marked invalid. There are no caught exceptions. Unsupported entrance checks are retained in raw data, not treated as successful fast integrations.

Two separately tightened VBM direct contour reference settings were evaluated: relative1e-7/absolute1e-9 and relative1e-9/absolute1e-11, using BinaryMag for uniform and BinaryMagDark for LD with explicit a1, a2=0 and LDlinear. Reference refinement changes are at most 5.50e-8 relative. All converged tested routes differ from the tighter VBM reference by less than their requested rtol; the largest discrepancy, 1.12e-5, is the contact algebraic result at rtol1e-3. This is observed agreement, not proof that VBM is exact or a derivative-accuracy check.

## Why triple looked unusually fast

The currently implemented binary source-disk routine uses ordinary binary_images calls at every point (general quintic roots, potentially warm-started), long-double point magnification/tangents, and minimum 2x8 + 4x16 = 80 source evaluations. Its successive radial Gauss rules are not nested.

The new triple smooth route instead reuses complete disjoint full-source image disks, Newton-corrects the four known physical image branches at each point, uses nested product-weight quadrature and can stop after 24 source points on the regular 1e-3 fixture. The preceding independent triple general-root audit checked all point counts and magnifications against a separate general degree-ten route; maximum point-relative difference was 1.56e-12. Ordinary 24-point versus 1984-point quadrature differed by about 7.6e-8 relative. See ../triple_disk_point_audit/REPORT.md. These are special smooth-case implementation advantages, not a reason source-plane integration supersedes caustic-capable methods.

The previously quoted triple ~0.07 ms is warm lens-preparation latency; fresh prepared objects measured roughly0.7–0.8 ms in ../triple_timing_route_audit/REPORT.md. In caustic-crossing cases, the source magnification is not smooth and image counts/branches can change; the proved smooth-disk route is rejected.

## Reproduction

kernel.cpp and kernel.so audit the production binary functions; kernel-value.cpp and value-overlay/source_disk_gradient.hpp add the diagnostic primal-only point loop. Build uses the same current static libraries, GNU C++17, O3, quadmath and GSL. run.py records production comparisons and VBM references; run_value.py reuses those saved references and measures all five routes. All sampled timings, gates, values, errors, counts, exceptions and first calls are in results.json/value-results.json. SHA256SUMS and provenance.json identify source, static libraries and the VBM extension. Production sources remain untouched.
