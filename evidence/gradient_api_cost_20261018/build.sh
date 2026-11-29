#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
prof=evidence/gradient_api_cost_20261018
args=(-O3 -DNDEBUG -std=gnu++17 -fPIC -fext-numeric-literals -I"$prof/instrumented" -I"$prof" -Iinclude -Isrc -Ithird_party/skowron_gould -isystem /home/nunota/.miniconda3/envs/myenv/include)
c++ "${args[@]}" -c "$prof/instrumented/lcbinint/magnification/finite_source_magnifier.cpp" -o "$prof/finite.o"
c++ "${args[@]}" -c "$prof/instrumented/lcbinint/magnification/algebraic_boundary/fused_gradient.cpp" -o "$prof/fused.o"
c++ "${args[@]}" "$prof/native_profile.cpp" "$prof/finite.o" "$prof/fused.o" -Wl,--start-group build-route-unified/liblcbinint_lightcurve.a build-route-unified/liblcbinint_magnification.a build-route-unified/liblcbinint_fused_gradient.a -Wl,--end-group /home/nunota/.miniconda3/envs/myenv/lib/libgsl.so /lib64/libcblas.so -lm -lquadmath -Wl,-rpath,/home/nunota/.miniconda3/envs/myenv/lib -o "$prof/native_profile"
