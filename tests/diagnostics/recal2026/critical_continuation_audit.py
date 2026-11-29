"""Bounded cold-geometry critical-curve diagnostic, not a coverage certificate."""
import argparse,hashlib,json,os,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from .probe_build import activate


def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--repeats',type=int,default=5);p.add_argument('--bins',type=int,nargs='+',default=[32,1400]);args=p.parse_args()
 os.environ['LCBININT_PROBE_STATS']='1'
 lc=activate();native=lc._lcbinint;args.output.mkdir(parents=True,exist_ok=False)
 geometries=[(1.3,1e-4),(1.1,1e-5),(.6,.3),(1.,1.),(2.,.1),(.7071067811865476,1.),(2.,1.),(1.,1e-8),(1.3,1e4)]
 rows=[]
 for s,q in geometries:
  for bins in args.bins:
   samples={};times={};counts={}
   for repeat in range(args.repeats):
    for mode in (('baseline','continuation') if repeat%2==0 else ('continuation','baseline')):
     if mode=='continuation':os.environ['LCBININT_CRITICAL_CONTINUATION']='1'
     else:os.environ.pop('LCBININT_CRITICAL_CONTINUATION',None)
     native.reset_probe_counters();start=time.perf_counter()
     branches=native._binary_critical_curve_diagnostic(s,q,bins)
     elapsed=time.perf_counter()-start;counter=native.probe_counters()
     samples[mode]=[np.asarray(b) for b in branches]
     times.setdefault(mode,[]).append(elapsed);counts.setdefault(mode,[]).append(counter)
   b=np.concatenate(samples['baseline']);c=np.concatenate(samples['continuation'])
   hausdorff=max(cKDTree(b).query(c)[0].max(),cKDTree(c).query(b)[0].max())
   qq=min(q,1/q);a=-abs(s) if q<1 else abs(s);m1=1/(1+qq);m2=qq*m1
   z=c[:,0]+1j*c[:,1];k=m1/(z-a)**2+m2/z**2
   row=dict(s=s,q=q,bins=bins,times=times,counters=counts,maximum_sample_distance=float(hausdorff),maximum_critical_residual=float(np.max(abs(abs(k)-1))),branch_lengths={mode:[len(b) for b in v] for mode,v in samples.items()})
   rows.append(row);print(s,q,bins,'build ratio',np.median([v['critical_build_seconds'] for v in counts['continuation']])/np.median([v['critical_build_seconds'] for v in counts['baseline']]),'fallback',counts['continuation'][-1]['critical_phase_solves'],'iterations',counts['continuation'][-1]['critical_newton_iterations'],'distance',hausdorff,flush=True)
 extension=Path(native.__file__)
 (args.output/'audit.json').write_text(json.dumps(dict(rows=rows,extension=str(extension),extension_sha256=hashlib.sha256(extension.read_bytes()).hexdigest()),indent=2))
 for name in ('src/lcbinint/magnification/finite_source_magnifier.cpp','tests/diagnostics/recal2026/critical_continuation_audit.py'):
  source=Path(name);target=args.output/'source-snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(source.read_bytes())

if __name__=='__main__':main()
