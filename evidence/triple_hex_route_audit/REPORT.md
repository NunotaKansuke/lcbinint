# Triple normal routing audit

The regular fixture selects hexadecapole for uniform and limb-darkened sources at default tolerance and explicit relative tolerances 1e-3 and 1e-4. The far fixture selects point source at default tolerance and hexadecapole with either explicit tolerance. All 12 conditions converged and agreed with the saved tighter native reference within the requested (or default 1e-3) relative tolerance.

Protocol: separate prepared states per method, four warm calls, sixteen interleaved timed calls, CPU 0, thread CPU time. Raw inputs, outputs, reasons and timings are in results.json; run.py reproduces the audit. Forced algebraic and diagnostic source-disk values use triple_disk_value_audit/stages.so.

The router includes the center point-source evaluation and normal routing/preparation; forced integrator timings have a different boundary. Therefore their totals do not establish intrinsic hexadecapole versus disk costs. The regular LD 1e-3 medians were approximately 0.206 ms normal router, 0.068 ms forced radial value, and 0.058 ms diagnostic disk value.

Source inspection: hexadecapole_triple uses twelve general triple_mag0 stencil evaluations plus the known center. The disk diagnostic instead tracks already enclosed physical images. Reusing image continuation in existing approximations is a separate optimization opportunity; its benefit is not established by this timing alone.

The explicit triple algebraic backend in lens_model.cpp directly calls algebraic_boundary_triple_mag and bypasses the ordinary triple_mag point/hex router. Triple gradient dispatch also directly integrates. Thus the previous forced-integrator wins do not establish a useful additional method in normal end-to-end routing. No production source was modified in this audit.
