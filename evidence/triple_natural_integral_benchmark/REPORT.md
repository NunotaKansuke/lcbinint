# Naturally routed triple finite-source integration benchmark

One triple geometry, twelve source disks: rho .075/.15/.3, centers (.07,.15),(.10,.15),(.13,.15),(.10,.18). U/linear LD u=.5; relative tolerance 1e-3/1e-4, absolute tolerance zero. Every condition screened with unmodified normal router. Separate persistent prepared state per engine and condition. First call recorded, then 3 warmups and 9 timed identical-point calls, rotating/reversing engine order, CPU0, thread CPU ms. Algebraic includes source support plus integration; floodfill includes center point and normal routing plus Cartesian floodfill. Geometry construction excluded for all. VBM MultiMag/MultiMagDark direct finite-source APIs, explicit Singlepoly/Multipoly/Nopoly, Tol=0, linear LD, a2=0. No gradient timings.

## Aggregate CPU times

Each cell is the median across the twelve physical source disks of the per-disk median CPU time. These are repeated-point warm timings, not light-curve throughput. One lens geometry only. No production solver changes.

| rtol | LD u | algebraic ms | Singlepoly ms | Multipoly ms | Nopoly ms | floodfill ms |
|---|---|---|---|---|---|---|
| 0.001 | 0.0 | 0.9712 | 0.5316 | 0.6632 | 1.5165 | 4.3787 |
| 0.001 | 0.5 | 1.2038 | 9.5231 | 12.0747 | 28.4933 | 4.3940 |
| 0.0001 | 0.0 | 0.9554 | 0.9534 | 1.2612 | 2.9453 | 8.1687 |
| 0.0001 | 0.5 | 1.5912 | 42.1066 | 54.8964 | 135.0228 | 9.4946 |

## Accuracy and route checks

Completed 48 conditions, 0 exclusions. Normal router methods: [2] (2 = Cartesian image-plane inverse ray).

Reference issues: 9; nonconverged native conditions at requested tolerances: 0; engine-condition differences above requested tolerance: 0.

References are independently recomputed with algebraic and all three VBM methods at rtol 1e-6 and 1e-7, absolute tolerance zero. Two native tight reference cases did not converge with the default refinement budget; both converged in the supplemental existing reference harness at rtol1e-9/atol1e-10, refined event centers and maximum_refinements512. The original failed attempts remain in the raw results. All measured values also pass the requested relative difference against these supplemental references. Tight algebraic versus VBM differences reach 9.12e-6, so the reference matrix is not certified at 1e-7. Mutual agreement and tightening stability are diagnostics, not proof of truth. All exceptions and disagreements are retained in checks.json. Floodfill reports its native convergence flag; VBM exposes no equivalent convergence flag in this harness.

Floodfill times include the center point-source call and normal routing; direct algebraic and VBM times include their per-source integration/support work but omit public dispatch and geometry construction. The different routing prefix prevents interpreting this as a perfectly isolated floodfill-kernel ratio. All five methods use separate prepared states. No gradient precision or overhead claim is made.

## Per-condition results

| source | rho | u | rtol | algebraic ms | Singlepoly ms | Multipoly ms | Nopoly ms | floodfill ms |
|---|---|---|---|---|---|---|---|---|
| [0.07, 0.15] | 0.075 | 0.0 | 0.001 | 1.5073 | 0.5639 | 0.7561 | 1.7123 | 4.5571 |
| [0.07, 0.15] | 0.075 | 0.0 | 0.0001 | 3.0805 | 0.9977 | 1.2795 | 2.9503 | 9.7878 |
| [0.07, 0.15] | 0.075 | 0.5 | 0.001 | 1.4181 | 6.5008 | 8.7230 | 20.5085 | 3.9695 |
| [0.07, 0.15] | 0.075 | 0.5 | 0.0001 | 4.3516 | 29.5167 | 38.2328 | 95.6562 | 9.2512 |
| [0.1, 0.15] | 0.075 | 0.0 | 0.001 | 1.2080 | 0.5544 | 0.7118 | 1.7087 | 4.0214 |
| [0.1, 0.15] | 0.075 | 0.0 | 0.0001 | 1.3970 | 1.1319 | 1.4943 | 3.5837 | 9.1175 |
| [0.1, 0.15] | 0.075 | 0.5 | 0.001 | 1.2348 | 7.9471 | 10.4615 | 25.0207 | 4.1343 |
| [0.1, 0.15] | 0.075 | 0.5 | 0.0001 | 1.5594 | 31.7091 | 42.1109 | 103.5375 | 10.3397 |
| [0.13, 0.15] | 0.075 | 0.0 | 0.001 | 1.2618 | 0.5687 | 0.7345 | 1.7575 | 3.6867 |
| [0.13, 0.15] | 0.075 | 0.0 | 0.0001 | 1.3664 | 1.0171 | 1.3404 | 3.2066 | 8.6754 |
| [0.13, 0.15] | 0.075 | 0.5 | 0.001 | 1.3553 | 6.7850 | 9.3204 | 21.6318 | 4.1836 |
| [0.13, 0.15] | 0.075 | 0.5 | 0.0001 | 1.6230 | 26.6158 | 37.8315 | 84.2396 | 10.1968 |
| [0.1, 0.18] | 0.075 | 0.0 | 0.001 | 0.7349 | 0.4432 | 0.5725 | 1.3719 | 3.5436 |
| [0.1, 0.18] | 0.075 | 0.0 | 0.0001 | 0.8550 | 0.8139 | 1.0800 | 2.5625 | 6.6600 |
| [0.1, 0.18] | 0.075 | 0.5 | 0.001 | 0.7747 | 6.1715 | 8.4675 | 19.3042 | 3.6023 |
| [0.1, 0.18] | 0.075 | 0.5 | 0.0001 | 1.0933 | 23.5515 | 31.9310 | 74.7449 | 7.9071 |
| [0.07, 0.15] | 0.15 | 0.0 | 0.001 | 0.6254 | 0.5071 | 0.6429 | 1.4847 | 4.3395 |
| [0.07, 0.15] | 0.15 | 0.0 | 0.0001 | 0.7097 | 0.9090 | 1.1945 | 2.7767 | 7.5824 |
| [0.07, 0.15] | 0.15 | 0.5 | 0.001 | 0.7810 | 7.8922 | 10.3375 | 24.7262 | 4.4868 |
| [0.07, 0.15] | 0.15 | 0.5 | 0.0001 | 1.3459 | 44.4885 | 56.9849 | 136.5132 | 10.2314 |
| [0.1, 0.15] | 0.15 | 0.0 | 0.001 | 0.6387 | 0.4505 | 0.5821 | 1.3365 | 4.0861 |
| [0.1, 0.15] | 0.15 | 0.0 | 0.0001 | 0.8091 | 0.9000 | 1.1774 | 2.6474 | 8.0978 |
| [0.1, 0.15] | 0.15 | 0.5 | 0.001 | 0.8047 | 10.1633 | 13.5389 | 31.9490 | 4.3600 |
| [0.1, 0.15] | 0.15 | 0.5 | 0.0001 | 1.0870 | 45.9891 | 62.2416 | 143.6814 | 9.7380 |
| [0.13, 0.15] | 0.15 | 0.0 | 0.001 | 0.6819 | 0.4763 | 0.6137 | 1.3524 | 4.4180 |
| [0.13, 0.15] | 0.15 | 0.0 | 0.0001 | 0.6854 | 0.8828 | 1.2429 | 2.9403 | 8.2397 |
| [0.13, 0.15] | 0.15 | 0.5 | 0.001 | 0.7225 | 8.9389 | 11.7385 | 27.4045 | 4.4279 |
| [0.13, 0.15] | 0.15 | 0.5 | 0.0001 | 0.7944 | 39.7246 | 52.8079 | 133.5323 | 8.5063 |
| [0.1, 0.18] | 0.15 | 0.0 | 0.001 | 0.7354 | 0.4990 | 0.6045 | 1.4338 | 4.0455 |
| [0.1, 0.18] | 0.15 | 0.0 | 0.0001 | 0.7476 | 0.8637 | 1.1161 | 2.6580 | 6.9215 |
| [0.1, 0.18] | 0.15 | 0.5 | 0.001 | 0.8419 | 10.1073 | 12.4109 | 29.5820 | 4.2624 |
| [0.1, 0.18] | 0.15 | 0.5 | 0.0001 | 0.9888 | 36.5397 | 50.1641 | 115.1263 | 8.1515 |
| [0.07, 0.15] | 0.3 | 0.0 | 0.001 | 1.1265 | 0.5356 | 0.6484 | 1.4192 | 5.2705 |
| [0.07, 0.15] | 0.3 | 0.0 | 0.0001 | 0.9395 | 0.8232 | 1.0652 | 2.4474 | 6.6270 |
| [0.07, 0.15] | 0.3 | 0.5 | 0.001 | 1.1728 | 10.3343 | 13.5128 | 32.1390 | 4.5415 |
| [0.07, 0.15] | 0.3 | 0.5 | 0.0001 | 2.1261 | 50.0783 | 64.4924 | 154.0129 | 8.0296 |
| [0.1, 0.15] | 0.3 | 0.0 | 0.001 | 0.9636 | 0.6127 | 0.7782 | 1.7960 | 6.0564 |
| [0.1, 0.15] | 0.3 | 0.0 | 0.0001 | 1.8045 | 1.0479 | 1.4651 | 3.4430 | 36.1961 |
| [0.1, 0.15] | 0.3 | 0.5 | 0.001 | 1.4774 | 15.6142 | 21.2306 | 51.9897 | 6.5488 |
| [0.1, 0.15] | 0.3 | 0.5 | 0.0001 | 5.7942 | 72.2671 | 95.5776 | 222.9413 | 10.7030 |
| [0.13, 0.15] | 0.3 | 0.0 | 0.001 | 1.6185 | 0.5277 | 0.6781 | 1.5484 | 5.3370 |
| [0.13, 0.15] | 0.3 | 0.0 | 0.0001 | 3.3310 | 1.3029 | 1.6665 | 3.9260 | 41.3436 |
| [0.13, 0.15] | 0.3 | 0.5 | 0.001 | 5.4901 | 17.1805 | 22.1989 | 50.7671 | 6.7784 |
| [0.13, 0.15] | 0.3 | 0.5 | 0.0001 | 10.9717 | 67.6850 | 90.0923 | 213.8235 | 11.2552 |
| [0.1, 0.18] | 0.3 | 0.0 | 0.001 | 0.9788 | 0.6390 | 0.7989 | 1.8406 | 6.3546 |
| [0.1, 0.18] | 0.3 | 0.0 | 0.0001 | 0.9713 | 1.0147 | 1.3266 | 3.0911 | 7.8894 |
| [0.1, 0.18] | 0.3 | 0.5 | 0.001 | 1.6337 | 16.2640 | 21.4110 | 50.2498 | 6.3626 |
| [0.1, 0.18] | 0.3 | 0.5 | 0.0001 | 2.0440 | 61.1238 | 90.7732 | 204.5777 | 8.9207 |
