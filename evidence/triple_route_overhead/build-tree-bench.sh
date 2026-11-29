#!/usr/bin/env bash
set -eu
base="$PWD/evidence/triple_route_overhead"
for mode in before after; do
 if [ "$mode" = before ]; then header="$base/before-regular_support.hpp"; else header="$PWD/src/lcbinint/magnification/algebraic_boundary/triple/regular_support.hpp"; fi
 TMPDIR="$base/compiler-tmp" /usr/bin/c++ -std=c++17 -O3 -DNDEBUG -fno-fast-math -ffp-contract=off -I src -I src/lcbinint/magnification/algebraic_boundary/triple -DREGULAR_HEADER="\"$header\"" "$base/tree_bench.cpp" build-triple-native/liblcbinint_lightcurve.a build-triple-native/liblcbinint_magnification.a build-triple-native/liblcbinint_fused_gradient.a -L /home/nunota/.miniconda3/envs/myenv/lib -Wl,-rpath,/home/nunota/.miniconda3/envs/myenv/lib -lgsl -lcblas -lm -lquadmath -o "$base/tree-$mode"
done
