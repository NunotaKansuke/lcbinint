#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
/usr/bin/c++ -O3 -DNDEBUG -std=c++17 -fno-fast-math -ffp-contract=off -Isrc \
 evidence/triple_point_benchmark_20261024/point.cpp src/lcbinint/model/triple_lens_geometry.cpp \
 -o evidence/triple_point_benchmark_20261024/point \
 -Wl,-rpath,/home/nunota/.miniconda3/envs/myenv/lib \
 build-triple-native/liblcbinint_magnification.a build-triple-native/liblcbinint_fused_gradient.a \
 /home/nunota/.miniconda3/envs/myenv/lib/libgsl.so /lib64/libcblas.so -lm -lquadmath
