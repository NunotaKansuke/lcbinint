#!/bin/bash
set -euo pipefail
# Run from experiments/algebraic_boundary. Read installed sources; write only project artifacts.
/usr/bin/c++ -O3 -DNDEBUG -std=c++17 -fPIC -shared -fno-fast-math -ffp-contract=off \
 -Ievidence/triple_contact_common_optimization/overlay -Isrc/lcbinint/magnification/algebraic_boundary/triple -Isrc -I/home/nunota/.miniconda3/envs/myenv/lib/python3.10/site-packages/VBMicrolensing/lib \
 evidence/triple_natural_integral_benchmark/kernel.cpp \
 build-triple-native/CMakeFiles/lcbinint_lightcurve.dir/src/lcbinint/model/triple_lens_geometry.cpp.o \
 build-triple-native/liblcbinint_magnification.a \
 /home/nunota/.miniconda3/envs/myenv/lib/python3.10/site-packages/VBMicrolensing/VBMicrolensing.so \
 -o evidence/triple_contact_common_optimization/candidate-dot.so -lquadmath
