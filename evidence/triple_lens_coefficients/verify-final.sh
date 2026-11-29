#!/bin/bash
set -euo pipefail
P=evidence/triple_lens_coefficients
export TMPDIR="$PWD/$P/compiler-tmp"
PY=/home/nunota/.miniconda3/envs/myenv/bin/python
cmake --build build-triple-native -j2 > "$P/build-native-final.log" 2>&1
ctest --test-dir build-triple-native --output-on-failure -j1 > "$P/ctest-final.log" 2>&1
cmake --build build-triple-algebraic-checked --target triple_radius triple_integrator -j2 > "$P/build-debug.log" 2>&1
cmake --build build-triple-algebraic-checked --target triple_lens_coefficients -j2 >> "$P/build-debug.log" 2>&1
ctest --test-dir build-triple-algebraic-checked --output-on-failure -j1 -R '^(triple_radius|triple_integrator|triple_lens_coefficients)$' > "$P/ctest-debug.log" 2>&1
bash "$P/kernel-build.sh" > "$P/build-kernel-final.log" 2>&1
bash "$P/build-point.sh" > "$P/build-point-final.log" 2>&1
"$PY" "$P/audit.py" > "$P/audit-final.log" 2>&1
"$PY" "$P/heldout.py" > "$P/heldout.log" 2>&1
"$PY" "$P/contact_heldout.py" > "$P/contact-heldout.log" 2>&1
"$PY" "$P/ld_extremes.py" > "$P/ld-extremes.log" 2>&1
"$PY" "$P/audit_public.py" > "$P/audit-public.log" 2>&1
"$PY" "$P/check_budget.py" > "$P/check-budget.log" 2>&1
"$PY" tests/triple_algebraic/validate_public.py --build build-triple-native --output "$P/gradient-vbm.json" --param-type vbm > "$P/gradient-vbm.log" 2>&1
"$PY" tests/triple_algebraic/validate_public.py --build build-triple-native --output "$P/gradient-lcbinint.json" --param-type lcbinint > "$P/gradient-lcbinint.log" 2>&1
"$PY" "$P/run.py" > "$P/run.log" 2>&1
"$PY" "$P/summarize.py" > "$P/summary.log" 2>&1
"$PY" "$P/paired_stream.py" > "$P/paired-final.log" 2>&1
"$PY" "$P/paired_contact_stream.py" > "$P/paired-contact-final.log" 2>&1
"$PY" "$P/cold_paired.py" > "$P/cold-paired.log" 2>&1
"$PY" "$P/stages.py" > "$P/stages-final.log" 2>&1
"$PY" "$P/matched_vbm.py" > "$P/matched-vbm.log" 2>&1
