"""Render six-panel figures from the final, source-identified polar campaign."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
INPUTS = ROOT / "figures/recal2026/adaptive-vbm-six-panel-20261014/inputs.tsv"
CAMPAIGN = ROOT / "tests/diagnostics/results/recal2026/polar-speed-20261014/fold-footprint-final-full"
PLOT_HELPER = ROOT / "tests/diagnostics/recal2026/make_adaptive_vbm_six_panel_20261014.py"
ARTIFACT = ROOT / "figures/recal2026/polar-final-vbm-six-panel-20261014"
RUN = ROOT / "tests/diagnostics/results/recal2026/polar-final-vbm-six-panel-20261014"
ALGORITHM = (
    "final adaptive polar kernel (radial discovery bins=4, angular ratio=256, "
    "analytic fold-residual correction)"
)
ERROR_COLOR_BOUNDARIES = (
    1.0e-5, 2.0e-5, 5.0e-5, 1.0e-4, 2.0e-4, 5.0e-4, 1.0e-3,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def verify_campaign() -> tuple[list[dict[str, str]], list[dict[str, str]], dict]:
    inputs = read_tsv(INPUTS)
    candidate_path = CAMPAIGN / "candidate.tsv"
    candidates = read_tsv(candidate_path)
    manifest = json.loads((CAMPAIGN / "manifest.json").read_text())
    summary = json.loads((CAMPAIGN / "summary.json").read_text())

    if len(inputs) != 7216 or len({row["geom_id"] for row in inputs}) != len(inputs):
        raise RuntimeError(f"unexpected six-panel input cohort: {len(inputs)} rows")
    if len(candidates) != 14432:
        raise RuntimeError(f"unexpected final polar result count: {len(candidates)}")

    # Confirm every numerical input in the paired run is the same geometry used
    # for the saved VBM reference and timing columns in the six-panel corpus.
    by_id = {row["geom_id"]: row for row in inputs}
    shard_rows = []
    for path in sorted(CAMPAIGN.glob("[0-9][0-9][0-9][0-9]-input.tsv")):
        with path.open() as stream:
            shard_rows.extend(line.rstrip("\n").split("\t") for line in stream if line.strip())
    if len(shard_rows) != len(inputs):
        raise RuntimeError(f"paired inputs differ in count: {len(shard_rows)} vs {len(inputs)}")
    for values in shard_rows:
        geom_id, s, q, rho, time, y, c = values
        row = by_id.get(geom_id)
        if row is None or any(
            float(actual) != float(row[key])
            for actual, key in ((s, "s"), (q, "q"), (rho, "rho"),
                                (time, "time"), (y, "y"), (c, "c"))
        ):
            raise RuntimeError(f"paired benchmark input does not match six-panel row {geom_id}")

    for relative, expected in manifest.get("source_files", {}).items():
        path = ROOT / relative
        if not path.exists() or sha256(path) != expected:
            raise RuntimeError(f"current source differs from final measured source: {relative}")

    keys = [(row["sample_id"], str(float(row["target"]))) for row in candidates]
    if len(set(keys)) != len(candidates):
        raise RuntimeError("duplicate final candidate geometry/target rows")
    expected_keys = {
        (row["geom_id"], str(float(target)))
        for row in inputs
        for target in ("0.001", "0.0001")
    }
    if set(keys) != expected_keys:
        raise RuntimeError("final polar results do not cover the six-panel cohort")
    if summary.get("conditions") != len(candidates):
        raise RuntimeError("final summary condition count disagrees with candidate.tsv")
    return inputs, candidates, manifest


def normalized_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    result = []
    for row in rows:
        result.append({
            "sample_id": row["sample_id"],
            "method": "final_polar",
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
    return result


def render(inputs: list[dict[str, str]], candidates: list[dict[str, str]], manifest: dict) -> None:
    ARTIFACT.mkdir(parents=True, exist_ok=True)
    RUN.mkdir(parents=True, exist_ok=True)
    (ARTIFACT / "inputs.tsv").write_bytes(INPUTS.read_bytes())
    spec = importlib.util.spec_from_file_location("adaptive_six_panel_helper", PLOT_HELPER)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load six-panel plotting helper: {PLOT_HELPER}")
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    helper.ARTIFACT = ARTIFACT
    helper.RUN = RUN

    helper.plot_and_report(
        inputs,
        normalized_rows(candidates),
        algorithm_name=ALGORITHM,
        speed_ratio_label=r"median $R=t_{\rm VBM}/t_{\rm polar}$",
        error_label="cell p95 relative difference vs saved VBM reference",
        algorithm_details=(
            "The explicit polar route starts from four radial discovery bins and angular ratio 256 "
            "(maximum angular depth 18). Adaptive angular/radial quadrature, stationary-root "
            "continuation, checked limb-root brackets, and analytic single-fold residual correction "
            "are inside the native timer. Center image roots are outside timing; caustic setup and "
            "one warm request are untimed. The final candidate timings are the median of three "
            "calls from the paired final campaign. Saved direct-VBM times are historical and were "
            "not retimed in that campaign."
        ),
        error_boundaries=ERROR_COLOR_BOUNDARIES,
    )

    summary_path = ARTIFACT / "summary.json"
    plot_summary = json.loads(summary_path.read_text())
    plot_summary["lower_panel_error_color_scale"] = {
        "shared_across_all_four_figures": True,
        "relative_difference_boundaries": list(ERROR_COLOR_BOUNDARIES),
    }
    summary_path.write_text(json.dumps(plot_summary, indent=2) + "\n")

    report = ARTIFACT / "REPORT.md"
    text = report.read_text()
    text = text.replace(
        "Each panel is regenerated from the 7,216-row input and 14,432 native results in this directory.",
        "Each panel uses the same 7,216 geometries at two tolerances (14,432 native results); "
        "the measured candidate rows remain in the paired campaign directory.",
    )
    text = text.replace(
        " Center image roots are computed before timing; caustic and seed geometry is built in an "
        "untimed warm call; three measured native calls provide each median. VBM times are retained "
        "from the previously measured warmed direct BinaryMag/BinaryMagDark calls and were not "
        "retimed here. The current C++ timer excludes Python and model setup; any binding-call "
        "overhead in the saved VBM times is retained.",
        "",
    )
    reproduction_start = text.find("Reproduce the native build")
    if reproduction_start >= 0:
        text = text[:reproduction_start]
    text += (
        "\n## Timing and reference scope\n\n"
        "All four lower-row error maps now use the same color boundaries "
        "(1e-5, 2e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3), so their colors can be compared "
        "directly across tolerance targets.\n\n"
        "The panels compare final polar timings with the saved direct BinaryMag/BinaryMagDark "
        "timings and compare magnifications with the saved VBM RelTol=1e-6 values. The final "
        "polar timings come from the source-identified paired campaign in "
        "`tests/diagnostics/results/recal2026/polar-speed-20261014/fold-footprint-final-full/`; "
        "the VBM timings and reference magnifications were retained from the six-panel input corpus. "
        "The lower panels show reference disagreement, not a certified error bound.\n\n"
        "Relative to the selected radial-hybrid predecessor, the final candidate adds zero saved-reference "
        "disagreements. Three older disagreements against the VBM reference remain visible below.\n\n"
        "Three historical saved-reference disagreements remain visible at 1e-4 (uniform geometry "
        "1361; linear limb-darkening geometries 1366 and 3486). An independent high-precision "
        "Green-boundary calculation supports the polar result for uniform geometry 1361. The two "
        "linear limb-darkening cases remain unresolved against an independent reference.\n\n"
        "The speed ratios against the previously selected radial-hybrid implementation are separate "
        "from the VBM comparison in the panels:\n\n"
        "| profile | target | median previous/current | current median ms |\n"
        "|---|---:|---:|---:|\n"
    )
    final_summary = json.loads((CAMPAIGN / "summary.json").read_text())
    for group in final_summary["groups"]:
        text += (
            f"|{group['profile']}|{group['target']:g}|"
            f"{group['median_baseline_over_candidate']:.3f}x|"
            f"{group['median_candidate_ms']:.4f}|\n"
        )
    text += (
        "\nAgainst the saved direct VBM timings shown in the upper panels, the polar median is "
        "slower for both uniform targets and linear limb darkening at 1e-3. It is faster for "
        "linear limb darkening at 1e-4 (median VBM/polar time 1.477). The VBM timings were not "
        "retimed alongside the final polar campaign.\n\n"
    )
    text += (
        "\nRender this figure from the saved final campaign with "
        f"`python {Path(__file__).relative_to(ROOT)}`. The plotting script checks that every saved "
        "benchmark input and current numerical source hash matches the final campaign before it "
        "renders.\n"
    )
    report.write_text(text)

    provenance_files = [
        INPUTS,
        CAMPAIGN / "candidate.tsv",
        CAMPAIGN / "baseline.tsv",
        CAMPAIGN / "manifest.json",
        CAMPAIGN / "summary.json",
        PLOT_HELPER,
        ROOT / "tests/diagnostics/recal2026/paper_six_panel_style.py",
        Path(__file__),
        ARTIFACT / "joined.tsv",
        ARTIFACT / "summary.json",
        report,
        *sorted(ARTIFACT.glob("uniform_*.png")),
        *sorted(ARTIFACT.glob("uniform_*.pdf")),
        *sorted(ARTIFACT.glob("linear_*.png")),
        *sorted(ARTIFACT.glob("linear_*.pdf")),
    ]
    provenance = {
        "algorithm": ALGORITHM,
        "input_rows": len(inputs),
        "candidate_rows": len(candidates),
        "candidate_campaign": str(CAMPAIGN.relative_to(ROOT)),
        "candidate_timing_summary": final_summary["groups"],
        "candidate_sources": manifest["source_files"],
        "comparison": (
            "saved direct VBM timings and saved RelTol=1e-6 magnifications; VBM timing was not "
            "retimed in the final paired polar campaign"
        ),
        "certified": False,
        "complete_error_model": False,
        "sha256": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in provenance_files
        },
    }
    (ARTIFACT / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")


def main() -> None:
    inputs, candidates, manifest = verify_campaign()
    render(inputs, candidates, manifest)
    print(json.dumps({
        "artifact": str(ARTIFACT.relative_to(ROOT)),
        "inputs": len(inputs),
        "conditions": len(candidates),
        "figures": sorted(path.name for path in ARTIFACT.glob("*.pdf")),
    }, indent=2))


if __name__ == "__main__":
    main()
