# Triple fixed-angle integration with shared limb images

This experimental kernel transports image positions between independent angular integration frames within one epoch. It is called through the local verified C entry point. The point-source translation unit is the exact solver snapshot used for these measurements.

From the repository root with GSL and a C++17 compiler installed, build and replay the saved uniform-source cases:

    cmake -S . -B build-pilot -DLCBININT_BUILD_PYTHON=OFF -DLCBININT_BUILD_TESTS=OFF
    cmake --build build-pilot --target lcbinint_magnification
    bash evidence/triple_angular_shared_limb/build.sh "$PWD/build-pilot/liblcbinint_magnification.a" "$PWD/build-pilot/event.so"
    python evidence/triple_angular_shared_limb/replay.py "$PWD/build-pilot/event.so"

The original comparison used an Intel Xeon Gold 6530 core, one fresh worker per epoch, one warm-up and 40 cyclically interleaved calls per implementation. Both VBM tolerances were 1e-5. The raw timing arrays in results/paired40.jsonl and results/holdout.jsonl are ordered as the previous pilot, this kernel, MultiMag, and MultiMagDark with zero limb darkening. Each record contains the input identifier and the converged 1e-8 radial reference. The independent holdout selected the 39 integration-required central epochs of 64 tracks (seed 120223). The summary hash labels refer to the original benchmark workspace layout.
