"""Compare paired baseline/ablation polar traces from boundary_support_pilot.

This diagnoses grid and visited-cell differences, not reference accuracy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


INTEGER_KEYS = {"nbin", "seeds", "phi_bins", "cells", "signature", "outer_enabled"}


def traces(path):
    rows = []
    for line in path.read_text().splitlines():
        if not line.startswith("POLAR_SEED_TRACE "):
            continue
        pairs = (field.split("=", 1) for field in line.split()[1:])
        rows.append({key: int(value) if key in INTEGER_KEYS else float(value)
                     for key, value in pairs})
    return rows


def analyze(directory):
    baseline = traces(directory/"baseline.log")
    ablation = traces(directory/"ablation.log")
    if len(baseline) != 1536 or len(ablation) != 1536:
        raise ValueError("expected four polar workloads, three 64+64 warmup/target pairs each")
    rows = []
    for index, (a, b) in enumerate(zip(baseline, ablation, strict=True)):
        if any(a[key] != b[key] for key in ("source_x", "source_y", "rho", "nbin")):
            raise ValueError(f"trace input mismatch at row {index}")
        # Existing pilot: each replicate warms 64 distinct epochs, then times
        # 64 target epochs. Only target rows support the comparison below.
        if index % 128 < 64:
            continue
        rows.append(dict(trace_index=index, workload=index//384,
                         repeat=(index%384)//128, epoch=index%64,
                         same_grid=a["phi_bins"] == b["phi_bins"],
                         same_cells=a["cells"] == b["cells"],
                         same_signature=a["signature"] == b["signature"],
                         relative_difference=abs(a["total_A"]-b["total_A"])/abs(a["total_A"]),
                         baseline=a, ablation=b))
    same_grid = [row for row in rows if row["same_grid"]]
    return dict(directory=str(directory.resolve()), target_epochs=len(rows),
                different_grid=sum(not row["same_grid"] for row in rows),
                same_grid_epochs=len(same_grid),
                same_grid_different_cells=sum(not row["same_cells"] for row in same_grid),
                same_grid_different_signature=sum(not row["same_signature"] for row in same_grid),
                same_grid_max_relative_difference=max(
                    (row["relative_difference"] for row in same_grid), default=0.0),
                max_relative_difference=max(row["relative_difference"] for row in rows),
                worst=max(rows,key=lambda row:row["relative_difference"]), rows=rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    args=parser.parse_args()
    output=analyze(args.directory)
    source=Path(__file__).read_bytes()
    output["analysis_source_sha256"]=hashlib.sha256(source).hexdigest()
    (args.directory/"polar-trace-analysis-source.py").write_bytes(source)
    (args.directory/"polar-trace-analysis.json").write_text(json.dumps(output,indent=2))
    print(json.dumps({key:value for key,value in output.items() if key!="rows"},indent=2))


if __name__ == "__main__":
    main()
