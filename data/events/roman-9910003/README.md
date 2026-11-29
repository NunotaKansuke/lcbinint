# Roman simulated event 9910003

This is the truth-known Roman WFI F146 event from the local GULLS run
roman_static_bound_planet_hammlet_batch100. The prepared input contains all
23,104 observations as time, flux, flux_error; times are GULLS simulation days
relative to simulation_zero_jd. The original .all.lc file is kept alongside it,
including the noiseless magnification in column 4.

Injected parameters from the run manifest are t0=18.75 d, tE=20.9931 d,
u0=0.03, alpha=62 deg, q=3e-4, s=1, and rho=1.02448e-3. The source is uniform
(LimbDarkeningU=0); annual parallax and lens orbital motion are off. truth.json
carries the full event row, and source.json records hashes and the
GULLS/Hammlet/lcbinint checkout provenance.

The angle mapping is measured from the implementations, not assumed from the
matching parameter names. GULLS evaluates VBBinaryLensing's position-based
BinaryMag2Dark, whose x frame is mirrored relative to lcbinint's
coordinates="vbm" trajectory frame. The equivalent injected geometry is
therefore u0_lcbinint=-u0_GULLS=-0.03 and
alpha_lcbinint=180 deg-alpha_GULLS=118 deg. At tol=reltol=1e-3, the runner
checks this conversion against the raw noiseless curve before starting emcee.

Run the injection-recovery chain from the repository root:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    taskset -c 0-7 python3 -S tests/diagnostics/roman_9910003_emcee.py

The default run uses 32 walkers, 512 steps, and 8 worker processes. Its
resumable backend and figures are written to `emcee_fixed_errors/`; after
changing the target step count, continue with `--resume`. The fit uses each
supplied flux error as-is (error scale fixed to 1) and profiles source and
baseline flux analytically. To make figures after a completed run:

    python3 -S tests/diagnostics/plot_roman_9910003_emcee.py

The chain starts near the injected parameters, so it tests local recovery in
that solution basin rather than blind global discovery.

To display a live progress bar for the running HDF backend, use:

    python3 -S tests/diagnostics/watch_roman_9910003_emcee.py --steps 512

Stopping the watcher does not stop the sampler.

The earlier `emcee/` directory holds an interrupted 8-parameter exploratory
chain that also fitted an error scale. It was stopped at 232 steps when the
error scale was removed from the requested model; do not interpret it as a
completed posterior.
