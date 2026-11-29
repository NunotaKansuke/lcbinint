import json,hashlib,subprocess,platform,sys,datetime,importlib.metadata
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent.parent
paths=[line[3:] for line in (P/'initial-status.txt').read_text().splitlines() if line]
unchanged=subprocess.check_output(['git','diff','--binary','--',*paths],cwd=R)==(P/'initial-dirty.patch').read_bytes()
files=list((R/'src/lcbinint/magnification/algebraic_boundary/triple').glob('*.hpp'))+[R/'src/lcbinint/magnification/point_source_magnifier.cpp',R/'python/lcbinint/__init__.py',R/'python/bind_lc.cpp',R/'tests/regression/test_triple_endpoint_promotion.py',R/'build-triple-native/lcbinint/_lcbinint.cpython-310-x86_64-linux-gnu.so',P/'baseline-build/lcbinint/_lcbinint.cpython-310-x86_64-linux-gnu.so']+list(P.glob('*.py'))+[P/'cases.json']
hashes={str(f.relative_to(R)):hashlib.sha256(f.read_bytes()).hexdigest()for f in files}
new=hashes['build-triple-native/lcbinint/_lcbinint.cpython-310-x86_64-linux-gnu.so'];old=hashes['evidence/triple_stress_20261028/baseline-build/lcbinint/_lcbinint.cpython-310-x86_64-linux-gnu.so']
assert {json.loads(f.read_text())['native_sha256']for f in (P/'fixed-rows').glob('*.json')}=={new}
for f in (P/'timing-rows').glob('*.json'):
 if f.name.endswith('.failed.json'):continue
 for e,d in json.loads(f.read_text())['engines'].items():assert d['native_sha256']==(old if e.startswith('before_')else new),(f,e)
z=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),host=platform.node(),head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),branch=subprocess.check_output(['git','branch','--show-current'],cwd=R,text=True).strip(),python=sys.version,VBMicrolensing=importlib.metadata.version('VBMicrolensing'),numpy=importlib.metadata.version('numpy'),budget=dict(max_cpu=8,max_ram_gib=16),unrelated_dirty_diff_unchanged=unchanged,hashes=hashes,limits='Finite matrix at relative1e-3/1e-4, absolute0; static single-source native triple, VBM coordinate convention, uniform/linearLD. All three VBM methods separately; tighter independent MP/NP references. No universal accuracy or speed certification. No gradient-error controller introduced.')
assert unchanged
(P/'final-provenance.json').write_text(json.dumps(z,indent=2));print('source/DSO and baseline/measurement identities verified; unrelated dirty work preserved')
