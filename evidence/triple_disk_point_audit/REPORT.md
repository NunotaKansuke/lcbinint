# Source-disk point-work audit

The fast triple disk path is not a fresh general polynomial solve at every quadrature point. Whole-source disjoint image disks and the total image count are established by the existing prepared-support machinery. Each point then Newton-corrects those four known image branches, proves a local image ball lies within the parent, and evaluates magnification plus seven implicit derivatives. This is the key omitted qualification in the earlier explanation of ordinary source-plane quadrature.

At fixed identical nodes and product weights, compare this tracked kernel against the native general degree-ten all-candidate solver. The latter may warm-start its ten polynomial roots; a second benchmark creates a fresh point solver per node. The general methods compute value only, while tracked computes value plus seven derivatives and local point bounds. Kernel timings exclude source/support/lens preparation and grid construction. Low-order kernels repeat 32 times (cold general 8 times); CPU0 thread CPU. These are illustrative kernel means, not complete epoch timings.

| Case | limb | Points | Tracked ms | General warm ms | General fresh ms | Max point relative difference |
|---|---:|---:|---:|---:|---:|---:|
| regular | 0 | 24 | 0.0314 | 0.2012 | 0.1581 | 3.5e-13 |
| regular | 0 | 56 | 0.0923 | 0.5253 | 0.3916 | 1.44e-12 |
| regular | 0 | 1984 | 2.5432 | 14.4614 | 12.1711 | 1.55e-12 |
| regular | 0.5 | 24 | 0.0282 | 0.1672 | 0.1375 | 3.5e-13 |
| regular | 0.5 | 56 | 0.0679 | 0.4013 | 0.3255 | 1.44e-12 |
| regular | 0.5 | 1984 | 2.5958 | 15.5894 | 15.6392 | 1.55e-12 |
| far | 0 | 24 | 0.0351 | 0.1791 | 0.1582 | 8.61e-16 |
| far | 0 | 56 | 0.0706 | 0.4221 | 0.3675 | 1.29e-15 |
| far | 0 | 1984 | 3.3124 | 17.6522 | 17.2404 | 1.94e-15 |
| far | 0.5 | 24 | 0.0383 | 0.2183 | 0.1954 | 8.61e-16 |
| far | 0.5 | 56 | 0.0770 | 0.3806 | 0.3418 | 1.29e-15 |
| far | 0.5 | 1984 | 2.4083 | 16.8727 | 17.1162 | 1.94e-15 |

All 8,256 point comparisons (profiles reuse coordinates) have matching image counts and valid tracked point enclosures; maximum relative magnification difference is 1.56e-12. This is an independent general-root comparison at the sampled points, not a complete independent proof of the continuum quadrature error.

| Case | limb | 24-point vs 1984-point general quadrature relative difference | 56-point vs 1984-point difference |
|---|---:|---:|---:|
| regular | 0 | 6.22e-08 | 3.61e-11 |
| regular | 0.5 | 7.57e-08 | 2.97e-11 |
| far | 0 | 4.23e-12 | 1.08e-15 |
| far | 0.5 | 5.15e-12 | 6.46e-16 |

Contact and large fixtures do not provide the required full-source image cover and are rejected before kernel timing. Their zero fields mean not applicable, not a fast successful integral.

The preceding separate-state epoch audit measured roughly 0.07–0.09 ms for a warm regular 1e-3 gradient query, including per-source support and integration but reusing lens preparation. Fresh prepared states cost roughly 0.7–0.8 ms on that run. Do not present the warm number as arbitrary first-call latency. See ../triple_timing_route_audit/REPORT.md for the paired stage/cold measurements.

The result is limited to smooth source disks with reusable image branches and a low-order converged quadrature. It gives no speed or correctness claim for caustic-crossing source disks; source-plane magnification then has singular structure and image topology can change. Inverse-ray and contour methods remain relevant for that regime. Production code was not modified.
