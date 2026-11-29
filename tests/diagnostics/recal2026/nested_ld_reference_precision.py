"""Audit VBM LD annulus cap separately from uniform contour tolerance."""
import json,time,hashlib,importlib.metadata
from pathlib import Path
import VBMicrolensing

def main():
 base=Path('tests/diagnostics/results/recal2026');saved=json.loads((base/'nested-ld-v5/summary.json').read_text());rows=[]
 for old in saved['rows']:
  r=old['input'];refs=[]
  for count in (100,256,512,1024):
   v=VBMicrolensing.VBMicrolensing();v.a1=.5;v.minannuli=count;v.Tol=1e-10;v.RelTol=1e-10;t=time.perf_counter()
   mag=float(v.BinaryMagDark(r['s'],r['q'],-r['x'],r['y'],r['rho'],1e-10));refs.append(dict(minannuli=count,magnification=mag,seconds=time.perf_counter()-t));print(r['s'],count,mag,flush=True)
  ref=refs[-1]['magnification'];rows.append(dict(input=r,references=refs,last_change=abs(ref-refs[-2]['magnification']),old_reference=old['references'][-1],old_reference_change=abs(ref-old['references'][-1]),shared_coarse_error=abs(old['shared']['magnification']-ref),shared_tight_error=abs(old['shared']['tight']['magnification']-ref),shared_tight_met=old['shared']['tight']['estimated_target_met']))
 out=base/'nested-ld-reference-v1';out.mkdir(exist_ok=False);pkg=Path(VBMicrolensing.__file__).parent;source=pkg/'lib/VBMicrolensingLibrary.cpp';result=dict(rows=rows,version=importlib.metadata.version('VBMicrolensing'),native_sha256=hashlib.sha256((pkg/'VBMicrolensing.so').read_bytes()).hexdigest(),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),source_path=str(source),scope='Installed VBM LD maxannuli=100; exposed minannuli forces more annuli; annulus convergence, not formal certification');(out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print('last changes',[r['last_change'] for r in rows]);print('tight errors',[r['shared_tight_error'] for r in rows])
if __name__=='__main__':main()
