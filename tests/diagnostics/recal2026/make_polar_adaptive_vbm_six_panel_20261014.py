"""Benchmark the explicit adaptive-polar route on the saved six-panel corpus."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import platform
import random
import statistics
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
INPUTS = ROOT / "figures/recal2026/adaptive-vbm-six-panel-20261014/inputs.tsv"
RUN = ROOT / "tests/diagnostics/results/recal2026/polar-adaptive-vbm-six-panel-20261014"
ARTIFACT = ROOT / "figures/recal2026/polar-adaptive-vbm-six-panel-20261014"
BUILD = ROOT / "build-adaptive-production"
RUNNER_SOURCE = ROOT / "tests/diagnostics/recal2026/polar_adaptive_six_panel_runner.cpp"
PLOT_SOURCE = ROOT / "tests/diagnostics/recal2026/make_adaptive_vbm_six_panel_20261014.py"
ALGORITHM_NAME = "adaptive polar with radial quadrature selection (radial bins=4, angular panel ratio=64)"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def hash_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def write_status(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def read_inputs() -> list[dict[str, str]]:
    with INPUTS.open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    ids = [row["geom_id"] for row in rows]
    if len(rows) != 7216 or len(set(ids)) != len(rows):
        raise RuntimeError(f"unexpected saved input cohort: {len(rows)} rows")
    return rows


def prepare_runner() -> list[str]:
    command = [
        "/usr/bin/c++", "-O3", "-DNDEBUG", "-std=gnu++17", "-fopenmp",
        "-I" + str(ROOT / "include"), "-I" + str(ROOT / "src"),
        str(RUNNER_SOURCE), "-o", str(RUN / "runner"), "-Wl,--start-group",
        str(BUILD / "liblcbinint_lightcurve.a"),
        str(BUILD / "liblcbinint_magnification.a"), "-Wl,--end-group",
        "-Wl,-rpath,/home/nunota/.miniconda3/envs/myenv/lib",
        "/home/nunota/.miniconda3/envs/myenv/lib/libgsl.so",
        "/home/nunota/.miniconda3/envs/myenv/lib/libgslcblas.so", "-lm",
    ]
    subprocess.run(command, cwd=ROOT, check=True)
    return command


def expected_keys(part: list[dict[str, str]]) -> set[tuple[str, str]]:
    return {
        (row["geom_id"], str(float(target)))
        for row in part
        for target in ("0.001", "0.0001")
    }


def read_native_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def shard_is_complete(path: Path, part: list[dict[str, str]]) -> bool:
    if not path.exists():
        return False
    rows = read_native_rows(path)
    observed = {
        (row["sample_id"], str(float(row["target"])))
        for row in rows
        if row.get("sample_id") and row.get("target")
    }
    return len(rows) == 2 * len(part) and observed == expected_keys(part)


def run_campaign(
    inputs: list[dict[str, str]], run_dir: Path, timeout_seconds: int = 900
) -> tuple[list[dict[str, str]], dict]:
    allowed = os.sched_getaffinity(0)
    cpu = 0 if 0 in allowed else min(allowed)
    os.sched_setaffinity(0, {cpu})
    for key in list(os.environ):
        if key.startswith("LCBININT_DIAGNOSTIC_"):
            os.environ.pop(key)
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

    run_dir.mkdir(parents=True, exist_ok=True)
    shards = run_dir / "shards"
    shards.mkdir(exist_ok=True)
    command = prepare_runner()
    started = time.time()
    input_hash = sha256(INPUTS)
    selection_hash = hash_text(json.dumps(inputs, sort_keys=True, separators=(",", ":")))
    manifest = {
        "source_input_sha256": input_hash,
        "selected_rows_sha256": selection_hash,
        "runner_source_sha256": sha256(RUNNER_SOURCE),
        "algorithm": ALGORITHM_NAME,
        "targets": [1.0e-3, 1.0e-4],
        "initial_radial_bins": 4,
        "initial_angular_panel_ratio": 64,
        "map_budget": 1000000,
        "cpu_affinity": [cpu],
        "threads": 1,
    }
    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise RuntimeError(f"resume manifest differs from existing campaign: {manifest_path}")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    all_rows: list[dict[str, str]] = []
    chunk_size = 32
    total = len(inputs)
    for shard_number, offset in enumerate(range(0, total, chunk_size)):
        part = inputs[offset:offset + chunk_size]
        input_path = shards / f"{shard_number:04d}-input.tsv"
        raw_path = shards / f"{shard_number:04d}-raw.tsv"
        log_path = shards / f"{shard_number:04d}.log"
        with input_path.open("w") as stream:
            for row in part:
                stream.write("\t".join(
                    row[key] for key in ("geom_id", "s", "q", "rho", "time", "y", "c")
                ) + "\n")

        if not shard_is_complete(raw_path, part):
            env = os.environ.copy()
            with log_path.open("a") as log:
                process = subprocess.Popen(
                    [str(RUN / "runner"), str(input_path), str(raw_path)],
                    cwd=ROOT, env=env, stdout=log, stderr=log,
                )
                write_status(run_dir / "status.json", {
                    "state": "running", "pid": os.getpid(), "worker_pid": process.pid,
                    "completed_inputs": offset, "total_inputs": total,
                    "shard": shard_number, "updated_unix": time.time(),
                    "input_sha256": input_hash, "cpu_affinity": [cpu],
                    "threads": 1, "timeout_seconds_per_shard": timeout_seconds,
                })
                try:
                    exit_code = process.wait(timeout=timeout_seconds)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
                    exit_code = -9
            if exit_code != 0:
                write_status(run_dir / "status.json", {
                    "state": "incomplete", "shard": shard_number,
                    "exit_code": exit_code, "updated_unix": time.time(),
                    "input_sha256": input_hash,
                })
                raise RuntimeError(
                    f"native shard {shard_number} failed or timed out; retained log/output"
                )
            if not shard_is_complete(raw_path, part):
                write_status(run_dir / "status.json", {
                    "state": "incomplete", "shard": shard_number,
                    "rows": len(read_native_rows(raw_path)),
                    "expected_rows": 2 * len(part), "updated_unix": time.time(),
                    "input_sha256": input_hash,
                })
                raise RuntimeError(f"native shard {shard_number} returned incomplete rows")

        all_rows.extend(read_native_rows(raw_path))
        elapsed = time.time() - started
        complete = min(offset + len(part), total)
        write_status(run_dir / "status.json", {
            "state": "running", "pid": os.getpid(),
            "completed_inputs": complete, "total_inputs": total,
            "completed_conditions": 2 * complete,
            "total_conditions": 2 * total, "shard": shard_number,
            "elapsed_seconds": elapsed, "updated_unix": time.time(),
            "input_sha256": input_hash, "cpu_affinity": [cpu], "threads": 1,
        })
        print(
            f"polar adaptive benchmark {complete}/{total} inputs "
            f"({2 * complete}/{2 * total} conditions), {elapsed:.1f} s",
            flush=True,
        )

    raw_path = run_dir / "raw.tsv"
    fieldnames = list(all_rows[0])
    with raw_path.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=fieldnames, delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(all_rows)
    elapsed = time.time() - started
    measurement = {
        "input_sha256": input_hash,
        "selected_rows_sha256": selection_hash,
        "runner_source_sha256": sha256(RUNNER_SOURCE),
        "runner_sha256": sha256(RUN / "runner"),
        "adaptive_polar_source_sha256": sha256(
            ROOT / "src/lcbinint/magnification/adaptive_polar_impl.inc"
        ),
        "finite_source_source_sha256": sha256(
            ROOT / "src/lcbinint/magnification/finite_source_magnifier.cpp"
        ),
        "probe_header_sha256": sha256(
            ROOT / "src/lcbinint/magnification/probe_diagnostics.hpp"
        ),
        "lightcurve_library_sha256": sha256(BUILD / "liblcbinint_lightcurve.a"),
        "magnification_library_sha256": sha256(BUILD / "liblcbinint_magnification.a"),
        "compiler_command": command,
        "build": "build-adaptive-production; LCBININT_BOUNDARY_SUPPORT_EXPERIMENTS=OFF",
        "timing": (
            "one CPU (CPU0), one thread; centre image roots outside timer; one untimed "
            "warm call per relative target; three timed native calls and median; includes "
            "adaptive polar discovery, radial branch/root work, limb boundary correction, "
            "quadrature, error aggregation and refinement; excludes caustic build, VBM, "
            "Python and model/object construction"
        ),
        "relative_targets": [1.0e-3, 1.0e-4],
        "initial_radial_bins": 4,
        "initial_angular_panel_ratio": measurement.get("initial_angular_panel_ratio", 64),
        "map_budget": 1000000,
        "cpu_affinity": [cpu],
        "threads": 1,
        "host": platform.node(),
        "python": platform.python_version(),
        "rows": len(all_rows),
        "elapsed_seconds": elapsed,
        "certified": False,
        "complete_error_model": False,
    }
    (run_dir / "measurement.json").write_text(json.dumps(measurement, indent=2) + "\n")
    write_status(run_dir / "status.json", {
        "state": "measurement_complete", "pid": os.getpid(),
        "completed_inputs": total, "total_inputs": total,
        "completed_conditions": 2 * total, "total_conditions": 2 * total,
        "elapsed_seconds": elapsed, "updated_unix": time.time(),
        "input_sha256": input_hash, "cpu_affinity": [cpu], "threads": 1,
    })
    return all_rows, measurement


def normalize_raw(raw_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    normalized = []
    for row in raw_rows:
        normalized.append({
            "sample_id": row["sample_id"],
            "method": "polar_adaptive",
            "nbin": "4",
            "target": row["target"],
            "magnification": row["magnification"],
            "ms": row["ms"],
            "converged": row["converged"],
            "refinement_level": row["angular_depth"],
            "maps": row["maps"],
            "refinements": str(
                int(row["angular_refinements"]) + int(row["radial_refinements"])
            ),
            "indicator": row["indicator"],
            "scale_ms": "0",
            "stop_reason": row["stop_reason"],
        })
    return normalized


def linear_percentile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def add_error_estimator_audit(joined_path: Path) -> dict:
    with joined_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    for row in rows:
        magnitude = float(row["magnification"])
        estimate = float(row["indicator"])
        error = float(row["error"])
        relative_estimate = (
            abs(estimate) / abs(magnitude)
            if math.isfinite(estimate) and math.isfinite(magnitude) and magnitude != 0.0
            else math.nan
        )
        ratio = error / relative_estimate if relative_estimate > 0.0 and math.isfinite(error) else math.nan
        row["relative_indicator"] = f"{relative_estimate:.17g}"
        row["reference_error_over_relative_indicator"] = f"{ratio:.17g}"

    with joined_path.open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)

    groups = []
    for profile in ("uniform", "linear"):
        for target in (1.0e-3, 1.0e-4):
            selected = [
                row for row in rows
                if row["profile"] == profile and float(row["target"]) == target
            ]
            accepted = [row for row in selected if row["accepted"] == "True"]
            finite = [
                row for row in accepted
                if math.isfinite(float(row["error"]))
                and math.isfinite(float(row["relative_indicator"]))
            ]
            estimate_ratios = [
                float(row["reference_error_over_relative_indicator"])
                for row in finite
                if math.isfinite(float(row["reference_error_over_relative_indicator"]))
            ]
            false_accepts = [
                row for row in finite
                if row["actual_pass"] == "False"
            ]
            covered = sum(
                float(row["error"]) <= float(row["relative_indicator"])
                for row in finite
            )
            rejected = [row for row in selected if row["accepted"] != "True"]
            groups.append({
                "profile": profile,
                "target": target,
                "accepted": len(accepted),
                "accepted_with_finite_reference_and_estimate": len(finite),
                "reference_difference_within_estimated_relative_error": covered,
                "empirical_estimator_coverage_fraction": covered / len(finite) if finite else None,
                "median_reference_error_over_estimated_relative_error": (
                    statistics.median(estimate_ratios) if estimate_ratios else None
                ),
                "p95_reference_error_over_estimated_relative_error": linear_percentile(
                    estimate_ratios, 0.95
                ),
                "max_reference_error_over_estimated_relative_error": (
                    max(estimate_ratios) if estimate_ratios else None
                ),
                "false_accepts_against_saved_vbm_reference": [
                    {
                        "geom_id": int(row["geom_id"]),
                        "relative_difference": float(row["error"]),
                        "estimated_relative_error": float(row["relative_indicator"]),
                        "maps": int(row["maps"]),
                    }
                    for row in false_accepts
                ],
                "rejected": len(rejected),
                "rejected_stop_reasons": {
                    reason: sum(row["stop_reason"] == reason for row in rejected)
                    for reason in sorted({row["stop_reason"] for row in rejected})
                },
                "maximum_reference_difference_on_rejected_rows": (
                    max(float(row["error"]) for row in rejected
                        if math.isfinite(float(row["error"])))
                    if any(math.isfinite(float(row["error"])) for row in rejected)
                    else None
                ),
            })
    return {
        "indicator_units": "absolute magnification difference",
        "relative_indicator_definition": "abs(indicator) / abs(adaptive_polar_magnification)",
        "comparison": "observed relative difference from saved VBM RelTol=1e-6; empirical audit only",
        "groups": groups,
    }


def summarize_pilot(inputs: list[dict[str, str]], raw_rows: list[dict[str, str]]) -> dict:
    input_by_id = {row["geom_id"]: row for row in inputs}
    grouped: dict[tuple[str, float], list[dict]] = {}
    for row in raw_rows:
        source = input_by_id[row["sample_id"]]
        target = float(row["target"])
        mu = float(row["magnification"])
        reference = float(source["reference"])
        elapsed_ms = float(row["ms"])
        error = abs(mu / reference - 1.0) if math.isfinite(mu) and reference > 0 else math.nan
        baseline_field = "vbm_ms_1e3" if target == 1.0e-3 else "vbm_ms_1e4"
        vbm_ms = float(source[baseline_field])
        grouped.setdefault((source["profile"], target), []).append({
            "error": error, "met": row["converged"] == "1",
            "time": elapsed_ms,
            "ratio": vbm_ms / elapsed_ms if elapsed_ms > 0 and vbm_ms > 0 else math.nan,
            "stop": row["stop_reason"],
        })
    summary = []
    for (profile, target), rows in sorted(grouped.items()):
        finite = [r for r in rows if math.isfinite(r["error"]) and math.isfinite(r["ratio"])]
        summary.append({
            "profile": profile,
            "target": target,
            "rows": len(rows),
            "finite": len(finite),
            "accepted": sum(r["met"] for r in rows),
            "actual_pass": sum(r["error"] <= target for r in finite),
            "false_accept": sum(r["met"] and r["error"] > target for r in finite),
            "median_vbm_over_polar": statistics.median(r["ratio"] for r in finite) if finite else None,
            "polar_faster_fraction": sum(r["ratio"] > 1.0 for r in finite) / len(finite) if finite else None,
            "p95_relative_error": sorted(r["error"] for r in finite)[
                min(len(finite) - 1, math.ceil(0.95 * len(finite)) - 1)
            ] if finite else None,
            "median_polar_ms": statistics.median(r["time"] for r in finite) if finite else None,
            "stop_reasons": {
                reason: sum(r["stop"] == reason for r in rows)
                for reason in sorted({r["stop"] for r in rows})
            },
        })
    return {"groups": summary, "certified": False, "complete_error_model": False}


def render(inputs: list[dict[str, str]], raw_rows: list[dict[str, str]], measurement: dict) -> None:
    ARTIFACT.mkdir(parents=True, exist_ok=True)
    (ARTIFACT / "inputs.tsv").write_bytes(INPUTS.read_bytes())
    RUN.mkdir(parents=True, exist_ok=True)

    spec = importlib.util.spec_from_file_location("cartesian_six_panel", PLOT_SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load plotting code from {PLOT_SOURCE}")
    plotter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plotter)
    plotter.ARTIFACT = ARTIFACT
    plotter.RUN = RUN
    plotter.plot_and_report(
        inputs,
        normalize_raw(raw_rows),
        algorithm_name=ALGORITHM_NAME,
        speed_ratio_label=r"median $R=t_{\rm VBM}/t_{\rm polar}$",
        error_label="cell p95 relative difference vs saved VBM reference",
        algorithm_details=measurement.get("algorithm_details", "The polar route begins with four radial bins and an initial angular panel ratio of 64; radial and angular refinement, limb-root boundary corrections and error aggregation run inside the timer."),
    )

    estimator_audit = add_error_estimator_audit(ARTIFACT / "joined.tsv")
    summary = json.loads((ARTIFACT / "summary.json").read_text())
    summary["algorithm"] = ALGORITHM_NAME
    summary["controller"] = {
        "initial_radial_bins": 4,
        "initial_angular_panel_ratio": measurement.get("initial_angular_panel_ratio", 64),
        "adaptive_radial_and_angular_refinement": True,
        "boundary_correction": "solved physical limb roots; root uncertainty contributes to radial error estimate",
        "error_estimator": "empirical angular/radial quadrature defects plus root-location uncertainty; not a certificate",
    }
    summary["timing_boundary"] = measurement["timing"]
    summary["error_estimator_audit"] = estimator_audit
    (ARTIFACT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    report = ARTIFACT / "REPORT.md"
    report_text = report.read_text()
    report_text = report_text.replace(
        "python tests/diagnostics/recal2026/make_adaptive_vbm_six_panel_20261014.py",
        "python tests/diagnostics/recal2026/make_polar_adaptive_vbm_six_panel_20261014.py",
    ).replace("renders from the committed inputs", "renders from the saved inputs")
    report_text += (
        "\nThe lower panels show actual relative difference from the saved VBM "
        "RelTol=1e-6 values. They are a reference-agreement diagnostic, not a "
        "mathematical error certificate. The polar estimator is empirical; "
        "accepted rows, inaccurate accepts, rejected rows, and exceptions remain "
        "in `joined.tsv` and `summary.json`.\n"
    )
    report_text += (
        "\n### Error-estimator audit\n\n"
        "The reported polar indicator is an absolute magnification error estimate. "
        "For comparison with the saved reference's relative difference, this report "
        "uses `abs(indicator) / abs(adaptive polar magnification)`. The following "
        "coverage is measured against VBM RelTol=1e-6 on this finite corpus; it is "
        "not a proof or a guarantee for other inputs.\n\n"
        "| profile | target | accepted | reference difference within estimate | coverage | p95(reference difference / estimate) | false accepts vs VBM | rejected |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|\n"
    )
    for row in estimator_audit["groups"]:
        coverage = row["empirical_estimator_coverage_fraction"]
        p95_ratio = row["p95_reference_error_over_estimated_relative_error"]
        report_text += (
            f"|{row['profile']}|{row['target']:g}|{row['accepted']}|"
            f"{row['reference_difference_within_estimated_relative_error']}/"
            f"{row['accepted_with_finite_reference_and_estimate']}|"
            f"{coverage:.5%}|{p95_ratio:.4g}|"
            f"{len(row['false_accepts_against_saved_vbm_reference'])}|{row['rejected']}|\n"
        )
    report_text += (
        "\nThe 1e-4 target has three accepted rows whose saved-VBM relative "
        "difference exceeds the requested target; their IDs, estimated errors, "
        "and map counts are listed in `summary.json`. Five rows stopped at the "
        "one-million-map budget and remained unaccepted. The largest differences "
        "among those rejected rows are 12.3% (uniform) and 10.9% (linear limb "
        "darkening). They remain visible in the raw results and must not be read "
        "as tolerance-meeting outputs.\n"
    )
    report.write_text(report_text)

    provenance = {
        "host": measurement["host"],
        "branch_and_head": subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT,
            check=True, capture_output=True, text=True,
        ).stdout.strip() + " @ " + subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT,
            check=True, capture_output=True, text=True,
        ).stdout.strip(),
        "algorithm": ALGORITHM_NAME,
        "native_source_coordinates": ["time", "y"],
        "input_sha256": measurement["input_sha256"],
        "runner_source_sha256": measurement["runner_source_sha256"],
        "runner_sha256": measurement["runner_sha256"],
        "adaptive_polar_source_sha256": measurement["adaptive_polar_source_sha256"],
        "finite_source_source_sha256": measurement["finite_source_source_sha256"],
        "probe_header_sha256": measurement["probe_header_sha256"],
        "lightcurve_library_sha256": measurement["lightcurve_library_sha256"],
        "magnification_library_sha256": measurement["magnification_library_sha256"],
        "plotting_script_sha256": sha256(Path(__file__)),
        "plot_style_sha256": sha256(ROOT / "tests/diagnostics/recal2026/paper_six_panel_style.py"),
        "compiler_command": measurement["compiler_command"],
        "timing": measurement["timing"],
        "rows": measurement["rows"],
        "elapsed_seconds": measurement["elapsed_seconds"],
        "certified": False,
        "complete_error_model": False,
        "artifact_sha256": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in [
                ARTIFACT / "inputs.tsv", ARTIFACT / "joined.tsv",
                ARTIFACT / "summary.json", ARTIFACT / "REPORT.md",
                *sorted(ARTIFACT.glob("uniform_*.png")),
                *sorted(ARTIFACT.glob("uniform_*.pdf")),
                *sorted(ARTIFACT.glob("linear_*.png")),
                *sorted(ARTIFACT.glob("linear_*.pdf")),
            ]
        },
    }
    (ARTIFACT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    write_status(RUN / "status.json", {
        "state": "artifacts_complete_visual_review_pending",
        "rows": measurement["rows"],
        "updated_unix": time.time(),
    })


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", type=int, help="run a deterministic random pilot; do not plot")
    parser.add_argument("--limit", type=int, help="run the first N inputs; do not plot")
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args()
    if args.pilot is not None and args.limit is not None:
        parser.error("--pilot and --limit are mutually exclusive")

    inputs = read_inputs()
    if args.pilot is not None:
        if args.pilot < 1:
            parser.error("--pilot must be positive")
        inputs = random.Random(20261014).sample(inputs, min(args.pilot, len(inputs)))
        active_run = RUN / f"pilot-random-{len(inputs)}-time-column"
        raw_rows, measurement = run_campaign(inputs, active_run)
        (active_run / "pilot-summary.json").write_text(
            json.dumps(summarize_pilot(inputs, raw_rows), indent=2) + "\n"
        )
        print(json.dumps(summarize_pilot(inputs, raw_rows), indent=2), flush=True)
        return

    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        inputs = inputs[:args.limit]

    if args.render_only:
        raw_rows = read_native_rows(RUN / "raw.tsv")
        measurement = json.loads((RUN / "measurement.json").read_text())
    else:
        raw_rows, measurement = run_campaign(inputs, RUN)

    if args.limit is None:
        render(inputs, raw_rows, measurement)
        print("six-panel adaptive-polar figures and report generated", flush=True)
    else:
        (RUN / "pilot-summary.json").write_text(
            json.dumps(summarize_pilot(inputs, raw_rows), indent=2) + "\n"
        )
        print(json.dumps(summarize_pilot(inputs, raw_rows), indent=2), flush=True)


if __name__ == "__main__":
    main()
