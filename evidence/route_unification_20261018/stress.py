"""Bounded reproduction of all saved 120 configurations, without VBM stalls."""
import json
from pathlib import Path
import subprocess
import sys

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
cases = json.loads((ROOT / "evidence/holonomic/stress_20261015/cases.json").read_text())
results = []
for i, case in enumerate(cases):
    try:
        p = subprocess.run([sys.executable,str(OUT/"audit.py"),"--phase","stress",
                            "--case",case["id"]],capture_output=True,text=True,
                           timeout=20,cwd=ROOT)
        (OUT/"stress").mkdir(exist_ok=True)
        (OUT/"stress"/(case["id"]+".log")).write_text(p.stdout+p.stderr)
        results.append(dict(case=case["id"], returncode=p.returncode))
    except subprocess.TimeoutExpired:
        results.append(dict(case=case["id"],timeout=20))
    (OUT/"stress_runs.json").write_text(json.dumps(results,indent=2)+"\n")
    if i%10==9: print(i+1,"/",len(cases),flush=True)
assert len(results)==120 and all(r.get("returncode")==0 for r in results)
