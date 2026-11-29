# Stopped diagnostic run

This fixed-grid Cartesian-96 chain was stopped at HDF iteration 52 of 512 on
2026-09-15 while investigating the two apparent caustic-tangency rejections.
It is an incomplete diagnostic artifact; do not use it as the 9910005 fit or
resume it as the recovery run. The cause was corrected in the caustic-entry
classifier, and the replacement run uses the native warm-up report with
automatic-routing fallback outside its calibrated geometry neighborhood.

See the event-level diagnosis in `../README.md`. The replacement chain is in
`../emcee_warmup/`.
