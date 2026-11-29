# Geometry-owned coefficient basis

The previous point-sign filter constructed the full boundary polynomial table independently for every source position/radius. Its lens geometry is fixed across a prepared backend, so the expensive algebra can be separated from X,Y,rho.

Write the cleared lens-map numerator as N=N0-wD, w=X+iY. The boundary numerator is

```
rho² |D|² - |N0-wD|²
= -|N0|² + (rho²-X²-Y²)|D|²
  + X*(N0*conj(D)+D*conj(N0))
  + iY*(D*conj(N0)-N0*conj(D)).
```

Each of these four Laurent coefficient families is transformed to the same angular sextic and radial degree-eight representation. The lens-only basis is formed once. Each source query combines four scalar/error-radius tables, then the existing radial evaluation and endpoint sign filter continue unchanged. The basis depends exactly on (m1,m2,a,bx,by); query tables still depend on all eight geometry fields. Source fluxes, integration results, nodes, and derivative results are not cached.

PreparedRegularSupport owns the basis context and attaches it to completed support plans. Integration shares only this lens context; source-dependent AngularCoefficientCache remains private to that integration. The owner resets the context on an exact lens identity change. LensCache::query and LensContext::table also validate identity. Strict/gradient integrations do not acquire the context in the value-only adapter. The public scalar binding's existing thread-local prepared support and the direct benchmark's prepared backend can reuse lens data across sources.

To avoid a new first-call penalty, the first three completed queries retain direct construction. A basis is built lazily only when a later query actually reaches the existing point-filter threshold (64 nonempty continuation requests). Short queries retain the old path. Source-independent basis initialization uses std::call_once, shared basis coefficients are immutable, and the query count is atomic so copied plans can share the context safely. Source-dependent tables and samples are never shared between integrations.

## Precision and adoption

A binary64 factored basis was implemented and tested. Its coefficient enclosures were wider and the integrated uniform trial was slower (e.g. large uniform rtol=1e-4 around 0.90x speedup), despite much faster coefficient construction. It is not used by production: binary64 requests retain direct construction. The source-independent basis is used only for the existing hardware long-double tier (64-bit significand) selected by strict endpoint budgets. This does not add quad integration, parameter derivatives, or a new precision tier.

In the isolated construction benchmark, 100 source queries took about 0.114 ms versus 3.78 ms for direct double construction, and 0.311 ms versus 12.96 ms for the 80-bit tier. Initial lens-only basis formation took about 0.180 / 0.478 ms. Both timed paths consume every constructed coefficient through a volatile checksum to prevent unused-result elimination. These figures describe coefficient construction plus that checksum, not whole-query speed.

The early-filter trial lowered activation from 64 to 4 after repeated geometry calls. Whole-query timing became worse for short queries, so this was rejected. The adopted candidate retains the previous 64-request activation condition. `point-early-filter`, `angular_topology-early-filter.hpp`, `paired-late.log`, and `point_polynomial-double-cached.hpp` preserve the negative trials.

`sign-ablation.log` compares direct/factored sign decisions. On the tested near-root grid, both 80-bit versions decided all 1588 points at each step. At 1e-12, double decided 1191 direct versus 1170 factored; larger tested steps had equal counts. This supports the wider-enclosure observation but is not a complete cost attribution for the integrated uniform slowdown.

## Verification protocol

The new lens_coefficients unit test compares 8960 coefficients against independent outward quad interval construction over varying lenses, masses, source coordinates, rho, and radius. It also tests exact identity rejection, lazy activation, and simultaneous initialization/query with different source positions. Existing point-sign, angular topology, integral, and derivative tests remain in the full suite. Final pipeline: native 20 tests, selected Debug radius/integrator/lens_coefficients, public/heldout/contact/LD/gradient matrices, then matched CPU0 before/after and VBM Singlepoly/Multipoly/Nopoly timing. Cold prepared objects are measured separately; final timings exclude compilation. Same tolerances and completeness gates are retained.

## Activation cost

activation.json measures complete new backend sequences without warmups. The first three completed queries retain direct construction. In the representative contact LD runs, query 4 pays about 0.33–0.35 ms extra to initialize the reusable basis; query 5 and later can benefit. This transient cost is separate from cold single-query and warmed throughput measurements, and is not hidden in the steady-state speedup. A short sequence that ends at activation can be slower.
