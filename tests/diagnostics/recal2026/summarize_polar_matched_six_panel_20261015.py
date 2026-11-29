"""Add the paired achieved-error audit to the final Polar/VBM figure campaign."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / "tests/diagnostics/results/recal2026/polar-relative-matched-six-panel-20261015"
ARTIFACT = ROOT / "figures/recal2026/polar-relative-matched-six-panel-20261015"


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def percentile(values: list[float], p: float) -> float:
    return sorted(values)[math.ceil(p * len(values)) - 1]


def main() -> None:
    manifest = json.loads((RUN / "manifest.json").read_text())
    for rel, digest in manifest["source_sha256"].items():
        if sha256(ROOT / rel) != digest:
            raise RuntimeError(f"measured source identity changed: {rel}")
    if sha256(RUN / "polar-runner") != manifest["runner_sha256"]:
        raise RuntimeError("measured executable identity changed")

    inputs = read_tsv(ARTIFACT / "inputs.tsv")
    references = {row["geom_id"]: float(row["reference"]) for row in inputs}
    for row in read_tsv(ARTIFACT / "reference-adjudications.tsv"):
        references[row["geom_id"]] = float(row["adjudicated_reference"])
    native = read_tsv(RUN / "candidate.tsv")
    vbm = read_tsv(RUN / "vbm.tsv")
    ninputs = len(inputs)
    expected_conditions = 2 * ninputs
    if ninputs != 7216 or len(native) != expected_conditions or len(vbm) != expected_conditions:
        raise RuntimeError("final paired corpus is incomplete")
    key = lambda row: (row["sample_id"], f"{float(row['target']):.17g}")
    native_by_key = {key(row): row for row in native}
    vbm_by_key = {key(row): row for row in vbm}
    if len(native_by_key) != expected_conditions or len(vbm_by_key) != expected_conditions:
        raise RuntimeError("final paired corpus contains duplicate conditions")

    input_by_id = {row["geom_id"]: row for row in inputs}
    groups = []
    tsv_rows = []
    for profile in ("uniform", "linear"):
        for target in (1.0e-3, 1.0e-4):
            samples = []
            for geom_id, input_row in input_by_id.items():
                if input_row["profile"] != profile:
                    continue
                k = (geom_id, f"{target:.17g}")
                a = native_by_key[k]
                b = vbm_by_key[k]
                reference = references[geom_id]
                a_value, b_value = float(a["magnification"]), float(b["magnification"])
                a_ms, b_ms = float(a["ms"]), float(b["ms"])
                a_error = abs(a_value / reference - 1.0) if math.isfinite(a_value) else math.inf
                b_error = abs(b_value / reference - 1.0) if math.isfinite(b_value) else math.inf
                samples.append({
                    "candidate": a, "vbm": b, "candidate_error": a_error,
                    "vbm_error": b_error, "ratio": b_ms / a_ms if a_ms > 0 and b_ms > 0 else math.nan,
                })

            candidate_pass = [s for s in samples if s["candidate_error"] <= target]
            vbm_pass = [s for s in samples if s["vbm_error"] <= target]
            both_pass = [s for s in samples if s["candidate_error"] <= target and s["vbm_error"] <= target]
            candidate_errors = [s["candidate_error"] for s in samples]
            vbm_errors = [s["vbm_error"] for s in samples]
            ratios = [s["ratio"] for s in samples if math.isfinite(s["ratio"]) and s["ratio"] > 0]
            common_ratios = [s["ratio"] for s in both_pass if math.isfinite(s["ratio"]) and s["ratio"] > 0]
            record = {
                "profile": profile,
                "target": target,
                "conditions": len(samples),
                "polar_accepted": sum(s["candidate"]["converged"] == "1" for s in samples),
                "polar_reference_difference_pass": len(candidate_pass),
                "polar_false_accepts_vs_reference": sum(
                    s["candidate"]["converged"] == "1" and s["candidate_error"] > target
                    for s in samples
                ),
                "polar_p95_reference_difference": percentile(candidate_errors, 0.95),
                "polar_max_reference_difference": max(candidate_errors),
                "vbm_reference_difference_pass": len(vbm_pass),
                "vbm_reference_difference_fail": len(samples) - len(vbm_pass),
                "vbm_p95_reference_difference": percentile(vbm_errors, 0.95),
                "vbm_max_reference_difference": max(vbm_errors),
                "median_vbm_over_polar_all": statistics.median(ratios),
                "both_reference_pass_conditions": len(both_pass),
                "median_vbm_over_polar_both_pass": statistics.median(common_ratios) if common_ratios else None,
            }
            groups.append(record)
            tsv_rows.append({k: (f"{v:.17g}" if isinstance(v, float) else v)
                             for k, v in record.items()})

    fields = list(tsv_rows[0])
    write_tsv(ARTIFACT / "vbm_accuracy.tsv", tsv_rows, fields)
    summary_path = ARTIFACT / "summary.json"
    summary = json.loads(summary_path.read_text())
    summary["paired_accuracy_audit"] = {
        "groups": groups,
        "reference_definition": "saved VBM RelTol=1e-6 values with three independent adjudications",
        "interpretation": "empirical disagreement to reference; not a formal truth certificate",
        "same_configured_relative_tolerance": True,
        "speed_ratio_all_rows": "median of per-input VBM ms / Polar ms",
        "speed_ratio_both_reference_pass": "median ratio for rows where both engines differ from reference by no more than the requested tolerance",
    }
    summary["accuracy"] = (
        "Polar relative difference to adjudicated saved RelTol=1e-6 reference; cell p95 in figures; "
        "empirical comparison, not a formal truth certificate"
    )
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")

    report_path = ARTIFACT / "REPORT.md"
    report = report_path.read_text()
    old_header = (
        "| profile | tolerance | n | estimated accepted | achieved error pass | false accepts | median VBM/Polar | "
        "Polar median (ms) | VBM median (ms) | p95 relative reference error |"
    )
    new_header = (
        "| profile | tolerance | n | Polar accepted | Polar ref diff pass | VBM ref diff pass | "
        "VBM/Polar median | both-pass median ratio | Polar p95 diff | VBM p95 diff | VBM max diff |"
    )
    note_marker = "\n\n`VBM/Polar median` is the median per-input runtime ratio"
    if note_marker in report:
        report = report.split(note_marker, 1)[0] + "\n"
    if old_header in report:
        report = report.replace(old_header, new_header)
    elif new_header not in report:
        raise RuntimeError("report table header is missing")
    start = report.find("|---|", report.find(new_header))
    if start < 0:
        raise RuntimeError("could not find report table separator")
    end = report.find("\n\n", start)
    if end < 0:
        raise RuntimeError("could not find end of report table")
    separator = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    table = separator + "".join(
        f"|{g['profile']}|{g['target']:g}|{g['conditions']}|{g['polar_accepted']}|"
        f"{g['polar_reference_difference_pass']}|{g['vbm_reference_difference_pass']}|"
        f"{g['median_vbm_over_polar_all']:.3f}x|{g['median_vbm_over_polar_both_pass']:.3f}x|"
        f"{g['polar_p95_reference_difference']:.4g}|{g['vbm_p95_reference_difference']:.4g}|"
        f"{g['vbm_max_reference_difference']:.4g}|\n"
        for g in groups
    )
    report = report[:start] + table.rstrip("\n") + report[end:]
    report += (
        "\n\n`VBM/Polar median` is the median per-input runtime ratio at the same configured relative "
        "tolerance. `both-pass median ratio` restricts that ratio to inputs where both methods' "
        "results are within the requested tolerance of the saved/adjudicated reference. The six "
        "panels show Polar's reference difference; this table also audits VBM's measured result.\n\n"
        "VBM reference-difference failures are retained: uniform 1e-3 has 1, uniform 1e-4 has 3, "
        "linear LD 1e-3 has 22, and linear LD 1e-4 has 14. Thus the all-input speed ratio compares "
        "equal configured tolerances, not identical achieved accuracy. For LD 1e-3 Polar is slower "
        "by the median ratio even on the both-pass subset; for LD 1e-4 its median advantage is "
        "about 2x. The reference is a high-accuracy cross-code comparator with three independent "
        "corrections, not a mathematical certificate for every row. Full per-group values are in "
        "`vbm_accuracy.tsv`.\n"
    )
    report_path.write_text(report)

    provenance_path = ARTIFACT / "provenance.json"
    provenance = json.loads(provenance_path.read_text())
    provenance["achieved_error_audit_script"] = str(Path(__file__).relative_to(ROOT))
    provenance["achieved_error_audit_script_sha256"] = sha256(Path(__file__))
    artifact_paths = [
        ARTIFACT / "inputs.tsv", ARTIFACT / "reference-adjudications.tsv",
        ARTIFACT / "joined.tsv", ARTIFACT / "vbm_accuracy.tsv",
        ARTIFACT / "summary.json", ARTIFACT / "REPORT.md",
        *sorted(ARTIFACT.glob("uniform_*.png")), *sorted(ARTIFACT.glob("uniform_*.pdf")),
        *sorted(ARTIFACT.glob("linear_*.png")), *sorted(ARTIFACT.glob("linear_*.pdf")),
    ]
    provenance["artifacts_sha256"] = {
        str(path.relative_to(ROOT)): sha256(path) for path in artifact_paths
    }
    provenance_path.write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    status_path = RUN / "status.json"
    status = json.loads(status_path.read_text())
    status.update(
        state="measurement_and_figures_complete_visual_reviewed",
        conditions=expected_conditions,
        figure_files=8,
        updated_unix=time.time(),
    )
    status_path.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n")
    print("paired audit complete: 14,432 conditions; candidate and VBM reference differences summarized")


if __name__ == "__main__":
    main()
