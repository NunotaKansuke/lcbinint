#!/bin/bash
set -euo pipefail
# Run from the canonical experiments/algebraic_boundary checkout.
export TMPDIR="$PWD/evidence/triple_source_certificate/compiler-tmp"
/usr/bin/c++ -O3 -DNDEBUG -std=c++17 -fno-fast-math -ffp-contract=off -Isrc evidence/triple_source_certificate/probe.cpp -o evidence/triple_source_certificate/probe -lquadmath
taskset -c 0 evidence/triple_source_certificate/probe < evidence/triple_source_certificate/inputs.txt > evidence/triple_source_certificate/results.jsonl 2> evidence/triple_source_certificate/checks.log
