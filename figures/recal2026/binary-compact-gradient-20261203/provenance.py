from pathlib import Path
import hashlib,json,subprocess,platform
from importlib.metadata import version
w=Path(__file__).resolve().parent;r=w.parents[2];lc=r/'experiments/algebraic_boundary';ad=r.parent/'autodiff-vbm/.claude/worktrees/autodiff-vbm-performance-b905f4'
def git(d,*cmd):return subprocess.check_output(['git','-C',str(d),*cmd])
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
paths=[w/'measure.py',w/'render.py',w.parent/'adaptive-vbm-six-panel-20261014/inputs.tsv',w.parent/'polar-relative-matched-six-panel-20261015/reference-adjudications.tsv',*list((r/'build-accuracy-20261127/angular-main/ffi-build/lcbinint').glob('*.so')),*list((ad/'src/autodiff_vbm').glob('*.so'))]
out=dict(revisions={},host=platform.node(),packages={k:version(k) for k in ('jax','jaxlib','VBMicrolensing','numpy')},hashes={str(p):digest(p) for p in paths},timing='One float64 static epoch, seven physical gradient parameters, current native LightCurve vs BinaryLightCurve / jitted synchronous jacfwd of autodiff-vbm BinaryLightCurve. Inputs prepared outside timing. One warmup then three alternating paired measurements; median per engine. Warm repeated identical calls include API and allow caches. Cores 20,21,22,23 for uniform value, uniform gradient, linear value, linear gradient. Absolute and relative tolerances both equal target for all engines. Gradient validity is obtained in a separate untimed diagnostics call with value and scaled gradient differences recorded. Prior 2643b747 value maps used atol 1e-12; current values are not a before/after speedup. Earlier atol=1e-12 linear-gradient pilot stopped before first paired row; excluded.')
for k,d in [('lcbinint',lc),('autodiff-vbm',ad)]:
 patch=git(d,'diff','HEAD');(w/(k+'.patch')).write_bytes(patch)
 out['revisions'][k]=dict(commit=git(d,'rev-parse','HEAD').decode().strip(),patch_sha256=hashlib.sha256(patch).hexdigest())
(w/'provenance.json').write_text(json.dumps(out,indent=2)+'\n')
