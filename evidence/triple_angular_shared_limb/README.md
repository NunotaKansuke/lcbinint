# Triple fixed-angle integration with shared limb images

This experimental kernel transports image positions between independent angular integration frames within one epoch. It is called through the local verified C entry point. The point-source translation unit is the exact solver snapshot used for these measurements.

From the repository root with GSL and a C++17 compiler installed, build and replay the saved uniform-source cases:

    cmake -S . -B build-pilot -DLCBININT_BUILD_PYTHON=OFF -DLCBININT_BUILD_TESTS=OFF
    cmake --build build-pilot --target lcbinint_magnification
    bash evidence/triple_angular_shared_limb/build.sh "$PWD/build-pilot/liblcbinint_magnification.a" "$PWD/build-pilot/event.so"
    python evidence/triple_angular_shared_limb/replay.py "$PWD/build-pilot/event.so"

The original comparison used an Intel Xeon Gold 6530 core, one fresh worker per epoch, one warm-up and 40 cyclically interleaved calls per implementation. Both VBM tolerances were 1e-5. The raw timing arrays in results/paired40.jsonl and results/holdout.jsonl are ordered as the previous pilot, this kernel, MultiMag, and MultiMagDark with zero limb darkening. Each record contains the input identifier and the converged 1e-8 radial reference. The independent holdout selected the 39 integration-required central epochs of 64 tracks (seed 120223). The summary hash labels refer to the original benchmark workspace layout.

## Grazing arcs and elongated images

The refinement results compare the shared-limb pilot at eb1a3a58, the revised kernel, MultiMag, and MultiMagDark in that order. The 106 previously measured epochs are in results/refinement/final.jsonl. A second draw of 64 previously unused tracks (seed 120229) produced 39 integration-required epochs in results/refinement/fresh.jsonl. Both sets use the same one-core 40-repeat timing protocol. The replay includes these 39 additional reference values.

At epoch 2 of case 512 the previous radial-sign bound rejected both 32 and 64 limb sectors. A separate bound derived from the lens mapping on the source circle retains the radial-sign check for elongated images. At epoch 1 of case 639 the old count scan repeatedly solved the point lens equation inside suspected crossing arcs. The revised scan can continue all ten complex roots to each probe and checks the enclosures and disjointness there before using the resulting image count.
