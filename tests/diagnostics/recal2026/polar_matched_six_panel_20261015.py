#!/usr/bin/env python3
"""Run the final adaptive Polar kernel and VBM on the same six-panel cohort."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
INPUTS = ROOT / "figures/recal2026/adaptive-vbm-six-panel-20261014/inputs.tsv"
RUN = ROOT / "tests/diagnostics/results/recal2026/polar-relative-matched-six-panel-20261015"
ARTIFACT = ROOT / "figures/recal2026/polar-relative-matched-six-panel-20261015"
BUILD = ROOT / "build-adaptive-production"
RUNNER_SOURCE = ROOT / "tests/diagnostics/recal2026/polar_adaptive_six_panel_runner.cpp"
PLOT_SOURCE = ROOT / "tests/diagnostics/recal2026/make_adaptive_vbm_six_panel_20261014.py"
STYLE_SOURCE = ROOT / "tests/diagnostics/recal2026/paper_six_panel_style.py"
AUDIT = ROOT / "tests/diagnostics/results/recal2026/polar-completion-audit-20261015/final-audit.json"
TARGETS = (1.0e-3, 1.0e-4)
VBM_ABSOLUTE_FLOOR = 1.0e-12
CHUNK_SIZE = 32
ALGORITHM = (
    "final adaptive Polar flood-fill (radial bins=4, angular ratio=256, "
    "independent angular checks and limb-boundary correction)"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_hash(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def write_tsv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0]) if rows else []
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def source_manifest() -> dict:
    paths = [
        ROOT / "src/lcbinint/magnification/adaptive_polar_impl.inc",
        ROOT / "src/lcbinint/magnification/adaptive_polar_polynomial.hpp",
        ROOT / "src/lcbinint/magnification/adaptive_polar_roots.hpp",
        ROOT / "src/lcbinint/magnification/finite_source_magnifier.cpp",
        ROOT / "src/lcbinint/magnification/probe_diagnostics.cpp",
        ROOT / "src/lcbinint/magnification/probe_diagnostics.hpp",
        RUNNER_SOURCE,
        PLOT_SOURCE,
        STYLE_SOURCE,
        Path(__file__).resolve(),
        BUILD / "liblcbinint_lightcurve.a",
        BUILD / "liblcbinint_magnification.a",
    ]
    return {str(path.relative_to(ROOT)): sha256(path) for path in paths}


def read_inputs() -> list[dict[str, str]]:
    rows = read_tsv(INPUTS)
    if len(rows) != 7216 or len({row["geom_id"] for row in rows}) != len(rows):
        raise RuntimeError(f"expected 7216 unique inputs, found {len(rows)}")
    for profile in ("uniform", "linear"):
        if sum(row["profile"] == profile for row in rows) != 3608:
            raise RuntimeError(f"unexpected input count for {profile}")
    return rows


def prepare_runner() -> tuple[Path, list[str]]:
    RUN.mkdir(parents=True, exist_ok=True)
    executable = RUN / "polar-runner"
    command = [
        "/usr/bin/c++", "-O3", "-DNDEBUG", "-std=gnu++17", "-fopenmp",
        "-I" + str(ROOT / "include"), "-I" + str(ROOT / "src"),
        str(RUNNER_SOURCE), "-o", str(executable), "-Wl,--start-group",
        str(BUILD / "liblcbinint_lightcurve.a"),
        str(BUILD / "liblcbinint_magnification.a"), "-Wl,--end-group",
        "-Wl,-rpath,/home/nunota/.miniconda3/envs/myenv/lib",
        "/home/nunota/.miniconda3/envs/myenv/lib/libgsl.so",
        "/home/nunota/.miniconda3/envs/myenv/lib/libgslcblas.so",
        "-lquadmath", "-lm",
    ]
    subprocess.run(command, cwd=ROOT, check=True)
    return executable, command


def vbm_call(solver, row: dict[str, str], target: float) -> float:
    s, q, rho = (float(row[key]) for key in ("s", "q", "rho"))
    x_vbm, y = -float(row["time"]), float(row["y"])
    if row["profile"] == "uniform":
        return float(solver.BinaryMag2(s, q, x_vbm, y, rho))
    return float(solver.BinaryMagDark(s, q, x_vbm, y, rho, VBM_ABSOLUTE_FLOOR))


def time_vbm_row(row: dict[str, str], solver) -> list[dict]:
    solver.a1 = float(row["c"])
    if row["profile"] == "linear":
        solver.SetLDprofile(solver.LDlinear)
    result = []
    for target in TARGETS:
        solver.Tol = VBM_ABSOLUTE_FLOOR
        solver.RelTol = target
        value = vbm_call(solver, row, target)  # untimed warm request
        times = []
        for _ in range(3):
            start = time.perf_counter_ns()
            value = vbm_call(solver, row, target)
            times.append((time.perf_counter_ns() - start) / 1.0e6)
        result.append({
            "sample_id": row["geom_id"],
            "profile": row["profile"],
            "target": f"{target:.17g}",
            "magnification": f"{value:.17g}",
            "ms": f"{statistics.median(times):.17g}",
            "repeat_ms": ",".join(f"{value:.17g}" for value in times),
            "stop_reason": "measured",
        })
    return result


def expected_keys(rows: list[dict[str, str]]) -> set[tuple[str, str]]:
    return {(row["geom_id"], f"{target:.17g}") for row in rows for target in TARGETS}


def run_campaign(inputs: list[dict[str, str]], runner: Path, manifest: dict) -> tuple[list[dict], list[dict]]:
    shards = RUN / "shards"
    shards.mkdir(parents=True, exist_ok=True)
    manifest_path = RUN / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous != manifest:
            raise RuntimeError("existing campaign manifest differs; refusing mixed resume")
    else:
        write_json(manifest_path, manifest)

    allowed = os.sched_getaffinity(0)
    cpu = 0 if 0 in allowed else min(allowed)
    os.sched_setaffinity(0, {cpu})
    for key in list(os.environ):
        if key.startswith("LCBININT_DIAGNOSTIC_"):
            os.environ.pop(key)
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

    from VBMicrolensing import VBMicrolensing

    solver = VBMicrolensing()
    all_candidate, all_vbm = [], []
    total_started = time.time()
    shard_count = math.ceil(len(inputs) / CHUNK_SIZE)
    for shard_id, offset in enumerate(range(0, len(inputs), CHUNK_SIZE)):
        part = inputs[offset:offset + CHUNK_SIZE]
        input_path = shards / f"{shard_id:04d}-input.tsv"
        candidate_path = shards / f"{shard_id:04d}-polar.tsv"
        vbm_path = shards / f"{shard_id:04d}-vbm.tsv"
        candidate_log = shards / f"{shard_id:04d}-polar.log"
        with input_path.open("w") as stream:
            for row in part:
                stream.write("\t".join(row[key] for key in
                    ("geom_id", "s", "q", "rho", "time", "y", "c")) + "\n")

        expected = expected_keys(part)
        have_candidate = candidate_path.exists() and len(read_tsv(candidate_path)) == 2 * len(part)
        have_vbm = vbm_path.exists() and len(read_tsv(vbm_path)) == 2 * len(part)
        if have_candidate:
            seen = {(r["sample_id"], f"{float(r['target']):.17g}") for r in read_tsv(candidate_path)}
            have_candidate = seen == expected
        if have_vbm:
            seen = {(r["sample_id"], f"{float(r['target']):.17g}") for r in read_tsv(vbm_path)}
            have_vbm = seen == expected

        def run_candidate() -> None:
            if candidate_path.exists() and not have_candidate:
                candidate_path.rename(candidate_path.with_suffix(".incomplete.tsv"))
            with candidate_log.open("a") as log:
                subprocess.run([str(runner), str(input_path), str(candidate_path)],
                               cwd=ROOT, stdout=log, stderr=log, check=True)
            if len(read_tsv(candidate_path)) != 2 * len(part):
                raise RuntimeError(f"candidate shard {shard_id} returned an incomplete row count")

        def run_vbm() -> None:
            if vbm_path.exists() and not have_vbm:
                vbm_path.rename(vbm_path.with_suffix(".incomplete.tsv"))
            values = []
            for row in part:
                try:
                    values.extend(time_vbm_row(row, solver))
                except Exception as exc:
                    for target in TARGETS:
                        values.append({
                            "sample_id": row["geom_id"], "profile": row["profile"],
                            "target": f"{target:.17g}", "magnification": "nan", "ms": "nan",
                            "repeat_ms": "", "stop_reason": "exception:" + repr(exc),
                        })
            write_tsv(vbm_path, values)

        # Alternate order across shards to reduce systematic thermal/order bias.
        tasks = [run_candidate, run_vbm] if shard_id % 2 == 0 else [run_vbm, run_candidate]
        if have_candidate:
            tasks = [task for task in tasks if task is not run_candidate]
        if have_vbm:
            tasks = [task for task in tasks if task is not run_vbm]
        for task in tasks:
            task()

        c_rows, v_rows = read_tsv(candidate_path), read_tsv(vbm_path)
        c_keys = {(r["sample_id"], f"{float(r['target']):.17g}") for r in c_rows}
        v_keys = {(r["sample_id"], f"{float(r['target']):.17g}") for r in v_rows}
        if c_keys != expected or v_keys != expected:
            raise RuntimeError(f"paired shard {shard_id} has missing or duplicate conditions")
        all_candidate.extend(c_rows)
        all_vbm.extend(v_rows)
        completed = min(offset + len(part), len(inputs))
        write_json(RUN / "status.json", {
            "state": "running", "completed_inputs": completed,
            "total_inputs": len(inputs), "completed_conditions": 2 * completed,
            "total_conditions": 2 * len(inputs), "shard": shard_id,
            "shards": shard_count, "elapsed_seconds": time.time() - total_started,
            "cpu_affinity": [cpu], "threads": 1,
        })
        print(f"paired Polar/VBM: {completed}/{len(inputs)} inputs; "
              f"{time.time() - total_started:.1f}s", flush=True)

    return all_candidate, all_vbm


def corrected_references(inputs: list[dict[str, str]]) -> tuple[list[dict[str, str]], list[dict]]:
    audit = json.loads(AUDIT.read_text())
    overrides = {}
    for item in audit["adjudications"]:
        overrides[str(item["id"])] = {
            "reference": float(item["independent_reference"]["value"]),
            "method": item["independent_reference"]["method"],
            "source": json.dumps(item["independent_reference"]["evidence"],
                                  sort_keys=True, separators=(",", ":")),
        }
    adjusted = []
    records = []
    for row in inputs:
        copy = dict(row)
        original = float(row["reference"])
        override = overrides.get(row["geom_id"])
        if override:
            copy["reference"] = f"{override['reference']:.17g}"
            records.append({
                "geom_id": row["geom_id"], "original_saved_reference": original,
                "adjudicated_reference": override["reference"],
                "method": override["method"], "evidence": override["source"],
            })
        adjusted.append(copy)
    return adjusted, records


def normalized_candidate(rows: list[dict]) -> list[dict]:
    result = []
    for row in rows:
        result.append({
            "sample_id": row["sample_id"], "method": "final_polar", "nbin": "4",
            "target": row["target"], "magnification": row["magnification"],
            "ms": row["ms"], "converged": row["converged"],
            "refinement_level": row["angular_depth"], "maps": row["maps"],
            "refinements": str(int(row["angular_refinements"]) + int(row["radial_refinements"])),
            "indicator": row["indicator"], "scale_ms": "0", "stop_reason": row["stop_reason"],
        })
    return result


def render(inputs: list[dict[str, str]], candidate: list[dict], vbm: list[dict],
           reference_overrides: list[dict], measurement: dict) -> None:
    ARTIFACT.mkdir(parents=True, exist_ok=True)
    # Keep the source corpus immutable and list its adjudicated reference overrides separately.
    (ARTIFACT / "inputs.tsv").write_bytes(INPUTS.read_bytes())
    write_tsv(ARTIFACT / "reference-adjudications.tsv", reference_overrides,
              ["geom_id", "original_saved_reference", "adjudicated_reference", "method", "evidence"])
    input_by_id = {row["geom_id"]: dict(row) for row in inputs}
    timing_by_key = {(row["sample_id"], f"{float(row['target']):.17g}"): row for row in vbm}
    for item in input_by_id.values():
        item["vbm_ms_1e3"] = timing_by_key[item["geom_id"], f"{1.0e-3:.17g}"]["ms"]
        item["vbm_ms_1e4"] = timing_by_key[item["geom_id"], f"{1.0e-4:.17g}"]["ms"]
    plotting_inputs = list(input_by_id.values())

    spec = importlib.util.spec_from_file_location("polar_six_panel_helper", PLOT_SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import plotting helper {PLOT_SOURCE}")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    helper.ARTIFACT = ARTIFACT
    helper.RUN = RUN
    helper.plot_and_report(
        plotting_inputs,
        normalized_candidate(candidate),
        algorithm_name=ALGORITHM,
        speed_ratio_label=r"median $R=t_{\rm VBM}/t_{\rm polar}$",
        error_label="cell p95 relative difference vs adjudicated RelTol=1e-6 reference",
        algorithm_details=(
            "Final explicit Polar flood-fill: 4 initial radial bins, angular ratio 256, "
            "adaptive angular/radial refinement, checked limb-root brackets, and boundary "
            "correction. Native timing includes discovery and integration, excludes initial "
            "center-image roots and caustic construction, and uses one warm plus three calls. "
            "VBM is freshly timed on the same input and target with one warm plus three direct "
            "BinaryMag2/BinaryMagDark calls at matching relative tolerances; shard order alternates between engines."
        ),
        error_boundaries=(1.0e-5, 2.0e-5, 5.0e-5, 1.0e-4, 2.0e-4, 5.0e-4, 1.0e-3),
    )

    summary_path = ARTIFACT / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["algorithm"] = ALGORITHM
    summary["timing_pairing"] = {
        "same_inputs_and_tolerances": True,
        "vbm_retimed": True,
        "calls_per_engine_target": "one warm call plus three measured; median reported",
        "shard_order": "alternated Polar-first and VBM-first across 32-input shards",
        "polar_boundary": "native kernel; initial center-image roots and caustic construction excluded",
        "vbm_boundary": "direct Python binding call; BinaryMag2/BinaryMagDark call included",
        "thread_budget": "one pinned CPU; native OpenMP and BLAS thread counts set to one",
    }
    summary["reference"] = {
        "base": "saved independent VBM RelTol=1e-6 reference in the original input corpus",
        "overrides": "three independently adjudicated VBM biases, listed in reference-adjudications.tsv",
        "interpretation": "agreement diagnostic, not a certified error bound",
        "certified": False,
    }
    summary["provenance"] = measurement
    write_json(summary_path, summary)

    report = ARTIFACT / "REPORT.md"
    report.write_text(
        f"# {ALGORITHM}: 6-panel VBM comparison\n\n"
        "The four figures each contain six panels (speed and relative-reference error across "
        "three parameter projections) for uniform/linear limb darkening at 1e-3/1e-4. They use "
        "the same 7,216 geometries and 14,432 conditions.\n\n"
        "Polar and VBM were freshly timed on the same inputs and relative tolerances. Each engine had one "
        "untimed warm call and three timed calls; per-input medians are shown. The run used one "
        "pinned CPU and alternated engine order by 32-input shard. Polar's C++ timer excludes "
        "center-image root setup and caustic construction; VBM is timed through its direct Python "
        "binding call. VBM used RelTol equal to the requested target and Tol=1e-12, below the "
        "relative stopping threshold. The lower panels compare against saved RelTol=1e-6 references, replacing "
        "the three independently adjudicated biased references documented in "
        "`reference-adjudications.tsv`. These are empirical agreement diagnostics, not formal "
        "error bounds.\n\n"
        "## Results by profile and requested tolerance\n\n"
        "| profile | tolerance | n | estimated accepted | achieved error pass | false accepts | median VBM/Polar | Polar median (ms) | VBM median (ms) | p95 relative reference error |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
        + "".join(
            f"|{g['profile']}|{g['target']:g}|{g['finite']}|{g['accepted']}|"
            f"{g['actual_pass']}|{g['false_accept']}|{g['median_vbm_over_adaptive']:.3f}x|"
            f"{g['median_adaptive_ms']:.4f}|{g['median_vbm_ms']:.4f}|{g['p95_actual_relative_error']:.4g}|\n"
            for g in summary["groups"]
        )
        + "\nThe cohort was designed for q-rho coverage and is not an iid speed sample. Ratio >1 "
        "means Polar is faster. Failed, exceptional, rejected, and inaccurate rows remain in "
        "`joined.tsv` and the raw TSVs in the campaign directory. The estimator is empirical; "
        "`certified=false` and `complete_error_model=false` remain in the recorded provenance.\n\n"
        "Reproduce with `/home/nunota/.miniconda3/envs/myenv/bin/python "
        "tests/diagnostics/recal2026/polar_matched_six_panel_20261015.py`.\n"
    )
    output_files = [
        ARTIFACT / "inputs.tsv", ARTIFACT / "reference-adjudications.tsv",
        ARTIFACT / "joined.tsv", ARTIFACT / "summary.json", ARTIFACT / "REPORT.md",
        *sorted(ARTIFACT.glob("uniform_*.png")), *sorted(ARTIFACT.glob("uniform_*.pdf")),
        *sorted(ARTIFACT.glob("linear_*.png")), *sorted(ARTIFACT.glob("linear_*.pdf")),
    ]
    provenance = dict(measurement)
    provenance["artifacts_sha256"] = {
        str(path.relative_to(ROOT)): sha256(path) for path in output_files
    }
    write_json(ARTIFACT / "provenance.json", provenance)
    write_json(RUN / "status.json", {
        "state": "measurement_and_figures_complete_visual_review_pending",
        "conditions": 2 * len(inputs), "updated_unix": time.time(),
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", type=int, help="deterministic paired smoke cohort; no figures")
    args = parser.parse_args()
    inputs = read_inputs()
    if args.pilot is not None:
        if args.pilot < 1:
            parser.error("--pilot must be positive")
        selected = random.Random(20261015).sample(inputs, min(args.pilot, len(inputs)))
        global RUN
        RUN = RUN / f"pilot-{len(selected)}"
    else:
        selected = inputs

    runner, command = prepare_runner()
    sources = source_manifest()
    from VBMicrolensing import VBMicrolensing
    vbm_binary = Path(inspect.getfile(VBMicrolensing)).resolve()
    manifest = {
        "input_sha256": sha256(INPUTS),
        "selected_rows_sha256": stable_hash(selected),
        "source_sha256": sources,
        "runner_sha256": sha256(runner),
        "runner_source_sha256": sha256(RUNNER_SOURCE),
        "algorithm": ALGORITHM,
        "targets": list(TARGETS),
        "initial_radial_bins": 4,
        "initial_angular_ratio": 256,
        "map_budget": 1000000,
        "cpu": 0 if 0 in os.sched_getaffinity(0) else min(os.sched_getaffinity(0)),
        "threads": 1,
        "vbm": {
            "package_version": importlib.metadata.version("VBMicrolensing"),
            "binding_binary": str(vbm_binary),
            "binding_binary_sha256": sha256(vbm_binary),
            "call": "BinaryMag2 for uniform; BinaryMagDark for linear LD",
            "RelTol": "target",
            "Tol": VBM_ABSOLUTE_FLOOR,
            "coordinates": "(-time, y)",
            "calls": "one warm plus three timed; median",
        },
        "native_command": command,
    }
    candidate, vbm = run_campaign(selected, runner, manifest)
    write_tsv(RUN / "candidate.tsv", candidate)
    write_tsv(RUN / "vbm.tsv", vbm)
    measurement = {
        "input_sha256": manifest["input_sha256"],
        "selected_rows_sha256": manifest["selected_rows_sha256"],
        "source_sha256": sources,
        "runner_sha256": manifest["runner_sha256"],
        "host": platform.node(),
        "python": sys.version,
        "cpu_affinity": manifest["cpu"],
        "thread_count": 1,
        "conditions": len(candidate),
        "vbm": manifest["vbm"],
        "certified": False,
        "complete_error_model": False,
        "manifest": manifest,
    }
    write_json(RUN / "measurement.json", measurement)
    if args.pilot is not None:
        print(json.dumps({"status": "pilot_complete", "inputs": len(selected),
                          "conditions": len(candidate), "run": str(RUN)}, indent=2))
        return
    adjusted, overrides = corrected_references(inputs)
    # Attach the newly measured VBM times to the plotted input rows.
    timing = {(row["sample_id"], f"{float(row['target']):.17g}"): row for row in vbm}
    for row in adjusted:
        row["vbm_ms_1e3"] = timing[row["geom_id"], f"{1.0e-3:.17g}"]["ms"]
        row["vbm_ms_1e4"] = timing[row["geom_id"], f"{1.0e-4:.17g}"]["ms"]
    render(adjusted, candidate, vbm, overrides, measurement)
    print("matched final Polar/VBM campaign and four six-panel figures complete", flush=True)


if __name__ == "__main__":
    main()
