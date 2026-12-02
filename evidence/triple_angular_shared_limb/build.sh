#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
root=$(cd ../.. && pwd)
archive=${1:?Pass the absolute path to liblcbinint_magnification.a}
output=${2:?Pass an absolute output path for the pilot shared library}
"${CXX:-g++}" -std=c++17 -O3 -shared -fPIC -I"$root/src" \
    -I"$root/src/lcbinint/magnification" -I"$root/third_party/skowron_gould" \
    -I"$root/include" $(gsl-config --cflags) event.cpp point_source_magnifier.cpp \
    "$archive" "$root/src/lcbinint/model/triple_lens_geometry.cpp" \
    -Wl,-rpath,"$(gsl-config --prefix)/lib" $(gsl-config --libs) -lquadmath -o "$output"
