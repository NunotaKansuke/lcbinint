# Current status

See [REPORT.md](REPORT.md) for the complete result and limits.

The coupled candidate passes 86 + 24 saved-reference conditions, 88 physical finite-difference comparisons, and the additional 120-condition matrix. It is substantially slower than the previous implementation and has not been adopted as the default. The existing public integrate/Python route remains unchanged. The candidate is explicitly available as integrate_coupled<true> with gradient_value_mesh=true.

Native build and regression test status are recorded separately in REPORT.md and the corresponding logs. No commit or push has been performed.
