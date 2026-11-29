"""Bounded, cache-aware shadow diagnostics for the boundary/support prototype.

Each mode runs in a fresh process because diagnostic switches are read once.
The reference build is optional and must be an unchanged baseline extension.
No reference accuracy/coverage claim is made from unchanged magnifications.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]


def _worker(build, mode, output, topology_matrix=False):
    # Import selection must precede every project import.
    os.environ["LCBININT_PROBE_BUILD"] = str(build)
    from .probe_build import activate

    lcbinint = activate()
    import numpy as np
    from .geometry import caustic_branches
    from .probe_corpus import _branch_extent

    blocks = []
    geometry_rows=[(1.3,1e-4,1.0),(1.1,1e-5,0.3)]
    if topology_matrix:
        geometry_rows.extend([(0.6,0.3,0.25),(1.0,1.0,0.3),(2.0,0.1,0.25)])
    for s, q, rho_factor in geometry_rows:
        branch = max(caustic_branches(s, q), key=_branch_extent)
        extent = _branch_extent(branch)
        centre = branch.mean(axis=0)
        blocks.append(dict(s=s, q=q, rho=extent*rho_factor, u0=float(centre[1]),
                           times=np.linspace(centre[0]-0.75*extent, centre[0]+0.75*extent, 64)))

    native = lcbinint._lcbinint
    samples = []
    for block_index, block in enumerate(blocks):
        for grid in ("cartesian", "polar"):
            for nbin in (16, 64):
                replicates = []
                values = []
                for repeat in range(3):
                    curve = lcbinint.LightCurve(lens="binary", options=lcbinint.Options(
                        coordinates="vbm", nbin=nbin, max_source_bins=nbin,
                        inverse_ray_grid=grid, caustic_bins=1400,
                        point_source_threshold=0.0, hexadecapole_threshold=0.0,
                        adaptive_hex_threshold=0.0))
                    parameters = dict(t0=0.0, tE=1.0,
                                      u0=block["u0"]+(repeat-1)*0.12*block["rho"],
                                      alpha=0.0, s=block["s"], q=block["q"],
                                      rho=block["rho"], limb_darkening_c=0.5)
                    # Same geometry, DIFFERENT source trajectory: warm caustics
                    # without warming the exact target result/seed cache.
                    curve.info(block["times"], **dict(
                        parameters, u0=parameters["u0"]+0.17*block["rho"]))
                    native.reset_probe_counters()
                    started = time.perf_counter()
                    info = curve.info(block["times"], **parameters)
                    elapsed = time.perf_counter()-started
                    counters = native.probe_counters()
                    if mode in ("baseline", "reference", "shadow") and counters["certified_solves"] == 0:
                        raise RuntimeError("target did not execute root probes; timing invalid")
                    vals = np.asarray(info.finite_source_magnifications, dtype=float)
                    if not np.isfinite(vals).all():
                        raise RuntimeError("nonfinite magnification")
                    values.append(vals.tolist())
                    replicates.append(dict(seconds=elapsed, counters=counters))
                median = sorted(replicates, key=lambda row: row["seconds"])[1]
                samples.append(dict(block_index=block_index, s=block["s"], q=block["q"],
                                    rho=block["rho"], grid=grid, nbin=nbin, epochs=64,
                                    magnifications=values, replicates=replicates,
                                    median=median))

    direct = None
    if mode == "shadow":
        from .geometry import caustic_branches

        rng = np.random.default_rng(20261012)
        statuses = {}
        mismatches = []
        resolved_inside = 0
        calls = 0
        filtered_calls = interval_agreements = 0
        count_seconds = root_seconds = 0.0
        for s, q in ((0.6, 0.3), (1.0, 1.0), (1.3, 1e-4), (1.1, 1e-5), (2.0, 0.1)):
            positions = rng.uniform(-2, 2, size=(100, 2)).tolist()
            for branch in caustic_branches(s, q):
                for index in np.linspace(0, len(branch)-1, 24, dtype=int):
                    for offset in (0.0, 1e-9, -1e-9, 1e-5, -1e-5):
                        positions.append((branch[index]+[0.0, offset]).tolist())
            for x, y in positions:
                started = time.perf_counter()
                count = native._binary_image_count_discriminant(s, q, x, y)
                count_seconds += time.perf_counter()-started
                started = time.perf_counter()
                reference = native._binary_safety_diagnostic(s, q, x, y).image_count
                root_seconds += time.perf_counter()-started
                interval = native._binary_image_count_discriminant(s, q, x, y, interval_only=True)
                filtered_calls += count["filtered"]
                if count["image_count"] >= 0 and interval["image_count"] >= 0:
                    interval_agreements += count["image_count"] == interval["image_count"]
                    if count["image_count"] != interval["image_count"]:
                        mismatches.append(dict(s=s, q=q, x=x, y=y,
                                               discriminant=count, interval=interval))
                calls += 1
                statuses[count["status"]] = statuses.get(count["status"], 0)+1
                if count["image_count"] >= 0:
                    resolved_inside += count["image_count"] == 5
                    if count["image_count"] != reference:
                        mismatches.append(dict(s=s, q=q, x=x, y=y,
                                               discriminant=count, reference=reference))
        direct = dict(calls=calls, filtered_calls=filtered_calls,
                      interval_agreements=interval_agreements,
                      statuses=statuses, resolved_inside=resolved_inside,
                      mismatches=mismatches, count_seconds=count_seconds,
                      root_seconds=root_seconds,
                      timing_note="Python dispatch included; root order is not a matched warm-cache benchmark")
    extension = Path(native.__file__).resolve()
    output.write_text(json.dumps(dict(
        mode=mode, build=str(build), extension=str(extension),
        extension_sha256=hashlib.sha256(extension.read_bytes()).hexdigest(),
        platform=platform.platform(), python=sys.version,
        environment={key: os.environ.get(key) for key in (
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "LCBININT_PROBE_STATS",
            "LCBININT_DISCRIMINANT_DIAGNOSTICS", "LCBININT_BOUNDARY_DIAGNOSTICS",
            "LCBININT_REPRESENTATIVE_PROBES", "LCBININT_POLAR_GRID_RADIUS",
            "LCBININT_POLAR_SEED_TRACE", "LCBININT_DISABLE_BENNETT_OUTER",
            "LCBININT_POLAR_GEOMETRY_GRID", "LCBININT_CAUSTIC_FACTOR", "LCBININT_POOLED_PROBE_LINKS", "LCBININT_PROBE_CONTINUATION", "LCBININT_CRITICAL_GRID_REPAIR", "LCBININT_CARTESIAN_GEOMETRY_OUTER_GUARD")},
        seed=20261012, samples=samples, direct=direct), indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--reference-build", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--representative", action="store_true")
    parser.add_argument("--monotone-rays", action="store_true")
    parser.add_argument("--fine-boxes", action="store_true")
    parser.add_argument("--ray-polynomial", action="store_true")
    parser.add_argument("--source-boxes", action="store_true")
    parser.add_argument("--critical-seeds", action="store_true")
    parser.add_argument("--critical-grid-repair", action="store_true")
    parser.add_argument("--geometry-outer-guard", action="store_true")
    parser.add_argument("--polyline-links", action="store_true")
    parser.add_argument("--verified-links", action="store_true")
    parser.add_argument("--caustic-factor", action="store_true")
    parser.add_argument("--pooled-links", action="store_true")
    parser.add_argument("--continuation", action="store_true")
    parser.add_argument("--topology-matrix", action="store_true")
    parser.add_argument("--count-ablation", action="store_true")
    parser.add_argument("--polar-grid-radius", type=float)
    parser.add_argument("--polar-trace", action="store_true")
    parser.add_argument("--polar-geometry-grid", action="store_true")
    parser.add_argument("--disable-outer", action="store_true")
    parser.add_argument("--worker", choices=("reference", "baseline", "shadow", "representative", "ablation", "polyline", "verified", "monotone", "fine", "ray", "cells", "critical"))
    args = parser.parse_args()
    if args.worker:
        _worker(args.build.resolve(), args.worker, args.output, args.topology_matrix)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"source.diff").write_text(subprocess.check_output(
        ["git", "diff"], cwd=ROOT, text=True))
    # git diff omits newly added files. Preserve our owned source files too;
    # unrelated untracked event/data work is deliberately excluded.
    source_paths = [
        "CMakeLists.txt", "python/lcbinint_pybind.cpp",
        "src/lcbinint/math/outward_interval.hpp",
        "src/lcbinint/math/filtered_ball.hpp",
        "src/lcbinint/magnification/binary_image_discriminant.cpp",
        "src/lcbinint/magnification/binary_image_discriminant.hpp",
        "src/lcbinint/magnification/caustic_factor_generated.hpp",
        "tests/diagnostics/recal2026/generate_caustic_factor.py",
        "tests/diagnostics/recal2026/caustic_factor_exact.json",
        "src/lcbinint/magnification/component_certificate.hpp",
        "src/lcbinint/magnification/component_certificate.cpp",
        "src/lcbinint/magnification/caustic_probe_links.hpp",
        "src/lcbinint/magnification/bennett_integration.hpp",
        "src/lcbinint/magnification/finite_source_magnifier.cpp",
        "src/lcbinint/magnification/finite_source_magnifier.hpp",
        "src/lcbinint/magnification/cartesian_run_fill.hpp",
        "src/lcbinint/magnification/probe_diagnostics.cpp",
        "src/lcbinint/magnification/probe_diagnostics.hpp",
        "tests/unit/test_boundary_support.cpp",
        "tests/diagnostics/recal2026/boundary_support_pilot.py",
    ]
    manifest = {}
    for path in source_paths:
        data = (ROOT/path).read_bytes()
        target = args.output/"source-snapshot"/path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        manifest[path] = hashlib.sha256(data).hexdigest()
    (args.output/"source-manifest.json").write_text(json.dumps(manifest, indent=2))
    modes = [("baseline", args.build), ("shadow", args.build)]
    if args.monotone_rays:
        modes.append(("monotone", args.build))
    if args.fine_boxes:
        modes.append(("fine", args.build))
    if args.ray_polynomial:
        modes.append(("ray", args.build))
    if args.source_boxes:
        modes.append(("cells", args.build))
    if args.critical_seeds:
        modes.append(("critical", args.build))
    if args.polyline_links:
        modes.append(("polyline", args.build))
    if args.verified_links:
        modes.append(("verified", args.build))
    if args.count_ablation:
        modes.append(("ablation", args.build))
    if args.representative:
        modes.append(("representative", args.build))
    if args.reference_build:
        modes.insert(0, ("reference", args.reference_build))
    for mode, build in modes:
        environment = os.environ.copy()
        environment.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", LCBININT_PROBE_STATS="1")
        for key in ("LCBININT_DISCRIMINANT_DIAGNOSTICS", "LCBININT_BOUNDARY_DIAGNOSTICS",
            "LCBININT_REPRESENTATIVE_PROBES", "LCBININT_POLAR_GRID_RADIUS",
            "LCBININT_POLAR_SEED_TRACE", "LCBININT_DISABLE_BENNETT_OUTER",
            "LCBININT_POLAR_GEOMETRY_GRID", "LCBININT_CAUSTIC_FACTOR", "LCBININT_POOLED_PROBE_LINKS", "LCBININT_PROBE_CONTINUATION", "LCBININT_CRITICAL_GRID_REPAIR", "LCBININT_CARTESIAN_GEOMETRY_OUTER_GUARD"):
            environment.pop(key, None)
        if args.continuation and mode == "verified":
            environment["LCBININT_PROBE_CONTINUATION"] = "1"
        if args.pooled_links and mode == "verified":
            environment["LCBININT_POOLED_PROBE_LINKS"] = "1"
        if args.caustic_factor and mode != "baseline":
            environment["LCBININT_CAUSTIC_FACTOR"] = "1"
        if args.polar_grid_radius is not None:
            environment["LCBININT_POLAR_GRID_RADIUS"] = str(args.polar_grid_radius)
        if args.polar_geometry_grid:
            environment["LCBININT_POLAR_GEOMETRY_GRID"] = "1"
        if args.geometry_outer_guard:
            environment["LCBININT_CARTESIAN_GEOMETRY_OUTER_GUARD"] = "1"
        if args.polar_trace:
            environment["LCBININT_POLAR_SEED_TRACE"] = "1"
        if args.disable_outer:
            environment["LCBININT_DISABLE_BENNETT_OUTER"] = "1"
        if mode == "shadow":
            environment.update(LCBININT_DISCRIMINANT_DIAGNOSTICS="1", LCBININT_BOUNDARY_DIAGNOSTICS="1")
        if mode == "monotone":
            environment["LCBININT_REPRESENTATIVE_PROBES"] = "monotone-rays"
        if mode == "fine":
            environment["LCBININT_REPRESENTATIVE_PROBES"] = "fine-boxes"
        if mode == "ray":
            environment["LCBININT_REPRESENTATIVE_PROBES"] = "ray-polynomial"
        if mode == "cells":
            environment["LCBININT_REPRESENTATIVE_PROBES"] = "source-boxes"
        if mode == "critical":
            environment["LCBININT_REPRESENTATIVE_PROBES"] = "critical-seeds"
            if args.critical_grid_repair:
                environment["LCBININT_CRITICAL_GRID_REPAIR"] = "1"
        if mode == "representative":
            environment["LCBININT_REPRESENTATIVE_PROBES"] = "1"
        if mode == "ablation":
            environment["LCBININT_REPRESENTATIVE_PROBES"] = "count-ablation"
        if mode in ("polyline", "verified") and not (args.continuation and mode == "verified"):
            environment["LCBININT_REPRESENTATIVE_PROBES"] = mode+"-links"
        command = [sys.executable, "-m", "tests.diagnostics.recal2026.boundary_support_pilot",
                   "--worker", mode, "--build", str(build.resolve()),
                   "--output", str((args.output/f"{mode}.json").resolve())]
        if args.topology_matrix:
            command.append("--topology-matrix")
        print(f"running {mode}", flush=True)
        with (args.output/f"{mode}.log").open("w") as log:
            subprocess.run(command, cwd=ROOT, env=environment, check=True,
                           stdout=log, stderr=subprocess.STDOUT)
    rows = {mode: json.loads((args.output/f"{mode}.json").read_text()) for mode, _ in modes}
    baseline, shadow = rows["baseline"], rows["shadow"]
    same = all(a["magnifications"] == b["magnifications"]
               for a, b in zip(baseline["samples"], shadow["samples"], strict=True))
    reference_same = None if "reference" not in rows else all(
        a["magnifications"] == b["magnifications"]
        for a, b in zip(baseline["samples"], rows["reference"]["samples"], strict=True))
    mismatch_count = len(shadow["direct"]["mismatches"])+sum(
        replicate["counters"]["discriminant_mismatches"]
        for sample in shadow["samples"] for replicate in sample["replicates"])
    summary = dict(shadow_values_equal=same, baseline_values_equal_reference=reference_same,
                   discriminant_mismatches=mismatch_count, direct=shadow["direct"],
                   baseline_commit=subprocess.check_output(
                       ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())
    for candidate_mode in ("representative", "ablation", "polyline", "verified", "monotone", "fine", "ray", "cells", "critical"):
        if candidate_mode not in rows:
            continue
        comparisons=[]
        for base, candidate in zip(baseline["samples"], rows[candidate_mode]["samples"], strict=True):
            pairs=[(x,y) for a,b in zip(base["magnifications"],candidate["magnifications"],strict=True)
                   for x,y in zip(a,b,strict=True)]
            comparisons.append(dict(s=base["s"],q=base["q"],grid=base["grid"],nbin=base["nbin"],
                changed=sum(x!=y for x,y in pairs),max_absolute_difference=max(abs(x-y) for x,y in pairs),
                max_relative_difference=max(abs(x-y)/abs(x) for x,y in pairs),
                baseline_seconds=base["median"]["seconds"],candidate_seconds=candidate["median"]["seconds"],
                baseline_counters=base["median"]["counters"],candidate_counters=candidate["median"]["counters"]))
        summary[candidate_mode+"_comparisons"]=comparisons
        summary[candidate_mode+"_acceptance"]="UNASSESSED: baseline differences are not reference errors"
    (args.output/"summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    if not same or reference_same is False or mismatch_count:
        raise SystemExit("prototype gate failed; retain artifacts")


if __name__ == "__main__":
    main()
