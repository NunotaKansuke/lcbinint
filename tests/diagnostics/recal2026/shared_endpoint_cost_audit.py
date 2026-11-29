"""Paired same-binary low-resolution cost of shared endpoint and internal remainder."""
import os,json,time,hashlib
from pathlib import Path
import numpy as np
from .probe_build import activate

def main():
 lc=activate();n=lc._lcbinint;b=Path('tests/diagnostics/results/recal2026');inputs=[r['input'] for r in json.load(open(b/'nested-ld-v5/summary.json'))['rows']];timing={}
 for c in [0.,.5,1.]:
  for bins in [16,32,64]:
   opts=lc.Options(source_bins=bins,max_source_bins=bins,mode=1,point_source_threshold=0.,hexadecapole_threshold=0.,adaptive_hex_threshold=0.)
   def batch(legacy):
    for key in ['LCBININT_DIAGNOSTIC_LEGACY_PHASE_RANGE','LCBININT_DIAGNOSTIC_LEGACY_CLOSED_GAP']:
     if legacy:os.environ[key]='1'
     else:os.environ.pop(key,None)
    return [n.binary_flux_estimate(r['x'],r['y'],s=r['s'],q=1/r['q'],rho=r['rho'],limb_darkening=n.LimbDarkening(c,0),options=opts) for r in inputs]
   a=batch(True);d=batch(False);assert all(x['magnification']==y['magnification'] for x,y in zip(a,d));raw=[]
   for repeat in range(11):
    sample={}
    for legacy in ([True,False] if repeat%2==0 else [False,True]):
     started=time.perf_counter();batch(legacy);sample['legacy' if legacy else 'candidate']=time.perf_counter()-started
    raw.append(sample)
   median={k:float(np.median([v[k] for v in raw])) for k in ['legacy','candidate']};median['ratio']=median['candidate']/median['legacy'];timing[f'{c}/{bins}']=dict(medians=median,raw=raw)
 os.environ.pop('LCBININT_DIAGNOSTIC_LEGACY_PHASE_RANGE',None);os.environ.pop('LCBININT_DIAGNOSTIC_LEGACY_CLOSED_GAP',None)
 out=b/'outer-phase-closed-gap-cost-v1';out.mkdir(exist_ok=False);(out/'summary.json').write_text(json.dumps(dict(timings=timing,native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),scope='Same binary and inputs, 11 alternating paired medians, five changing pilot geometries, no extra maps; legacy path restores unit phase range and independent gap endpoint fallback; zero-amplitude gap work is skipped in both timing paths'),indent=2)+'\n');print({k:v['medians'] for k,v in timing.items()})
if __name__=='__main__':main()
