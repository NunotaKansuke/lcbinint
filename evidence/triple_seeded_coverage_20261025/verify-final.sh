#!/bin/bash
set -euo pipefail
phase=evidence/triple_seeded_coverage_20261025
python=/home/nunota/.miniconda3/envs/myenv/bin/python
export TMPDIR="$PWD/$phase/compiler-tmp"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
bash "$phase/kernel-build.sh" > "$phase/build-kernel-final.log" 2>&1
bash "$phase/build-point.sh" > "$phase/build-point-final.log" 2>&1
for step in run summarize paired_stream paired_contact_stream cold_paired stages paired_grazing make_report heldout contact_heldout ld_extremes audit_public check_budget; do
 echo "$step START"
 "$python" "$phase/$step.py" > "$phase/$step-final.log" 2>&1
 echo "$step PASS"
done
for parametrization in vbm lcbinint; do
 echo "gradient-$parametrization START"
 "$python" tests/triple_algebraic/validate_public.py --build build-triple-native --output "$phase/gradient-$parametrization.json" --param-type "$parametrization" > "$phase/gradient-$parametrization.log" 2>&1
 echo "gradient-$parametrization PASS"
done
