# Polar contact redesign handoff

Selected code: `src/lcbinint/magnification/adaptive_polar_impl.inc`.

Evidence and reproducible commands: `tests/diagnostics/results/recal2026/polar-contact-redesign-20261014/REPORT.md`.

Implemented isolated-contact t-space integration/adaptation, degree-eight embedded half-integral comparison, and independently checked seed discrepancies. Safety factor64, contact-position/radial errors, topology fallback and discovery guards remain. CALIBRATED=false; certified=false; complete_error_model=false.

Matched same-HEAD 48-case LD benchmark: previous/new median ratios1.140441 at1e-3 and1.218637 at1e-4. Fresh VBM/new medians0.273309 and1.369908. LD1e-3 goal not reached.

Validation:795 saved valid conditions (3 uncertain),288 contact,108 earlier regression,34 API checks pass. New holdout108:96 usable references,12 uncertain; zero violations after independent MP50 Green correction of one biased VBM uniform reference (3 target conditions). Raw disagreements are preserved.

Next target: initial smooth-panel defect, now about51% of indicated budget; existing nine-node initial experiment failed a known case, so preserve independent source-centre and discovery witnesses. Do not infer a full-survey result from the48-case matrix. Existing six-panel figures belong to the previous implementation.

No commit/push or index changes were made by this task; other staged and untracked work must be preserved.
