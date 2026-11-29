#!/bin/bash
set -euo pipefail
# Run from experiments/algebraic_boundary. Read installed sources; write only project artifacts.
/usr/bin/c++ -O3 -DNDEBUG -DPRIMARY=1 -std=c++17 -fPIC -shared -fno-fast-math -ffp-contract=off \
 -Isrc/lcbinint/magnification/algebraic_boundary/triple -Isrc -I/home/nunota/.miniconda3/envs/myenv/lib/python3.10/site-packages/VBMicrolensing/lib \
 evidence/triple_boundary_prediction/origin.cpp \
 build-triple-native/CMakeFiles/lcbinint_lightcurve.dir/src/lcbinint/model/triple_lens_geometry.cpp.o \
 build-triple-native/liblcbinint_magnification.a \
 /home/nunota/.miniconda3/envs/myenv/lib/python3.10/site-packages/VBMicrolensing/VBMicrolensing.so \
 -o evidence/triple_boundary_prediction/origin1.so -lquadmath
