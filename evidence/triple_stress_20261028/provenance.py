import json,hashlib,subprocess,platform
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent.parent
files=list((R/'src/lcbinint/magnification/algebraic_boundary/triple').glob('*.hpp'))+[R/'build-triple-native/lcbinint/_lcbinint.cpython-310-x86_64-linux-gnu.so',P/'campaign.py',P/'cases.json']
z=dict(head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),host=platform.node(),budget=dict(cpu=8,ram_gib=16),hashes={str(f.relative_to(R)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files},protocol='Public default native LightCurve; VBM5.5 Singlepoly/Multipoly/Nopoly, Tol=0 RelTol=request. Seed20261028. Matrix timings are diagnostic only, separate serial affinity-pinned measurement follows. Each worker timeout120s AS8GiB, one thread. Existing dirty JAX work preserved.')
(P/'provenance.json').write_text(json.dumps(z,indent=2))
