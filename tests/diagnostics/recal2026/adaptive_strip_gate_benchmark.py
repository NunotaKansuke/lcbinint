"""Bounded strip setup ablation; identical binary, alternating runtime policy."""
import csv,json,os,subprocess,statistics
from pathlib import Path
P=Path(__file__).resolve().parents[3]/'tests/diagnostics/results/recal2026/correction-accuracy-cost-20261013'
def main():
 os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
 for rep in range(5):
  for mode in (['off','on'] if rep%2==0 else ['on','off']):
   env=os.environ.copy();env.pop('LCBININT_DIAGNOSTIC_STRIP_SETUP_GATE',None)
   if mode=='on':env['LCBININT_DIAGNOSTIC_STRIP_SETUP_GATE']='1'
   subprocess.run([str(P/'runner-adaptive-after'),str(P/'input.tsv'),str(P/f'strip-gate-{mode}-{rep}.tsv'),'adaptive'],env=env,check=True)
  print('repeat',rep,flush=True)
 inputs=json.loads((P/'inputs.json').read_text());rows={}
 for mode in ['off','on']:
  for rep in range(5):
   for r in csv.DictReader((P/f'strip-gate-{mode}-{rep}.tsv').open(),delimiter='\t'):rows[(mode,rep,int(r['sample_id']),float(r['target']))]=r
 groups=[]
 for profile in ['uniform','linear']:
  for tol in [1e-3,1e-4]:
   pairs=[];bad=0;accepted=0;deltas=[]
   for i in inputs:
    if i['profile']!=profile:continue
    a=[rows[('off',rep,i['sample_id'],tol)] for rep in range(5)];b=[rows[('on',rep,i['sample_id'],tol)] for rep in range(5)]
    pairs.append((statistics.median(float(x['ms']) for x in a),statistics.median(float(x['ms']) for x in b)))
    accepted+=int(b[0]['converged']);bad+=int(b[0]['converged']) and abs(float(b[0]['magnification'])/i['reference']-1)>tol;deltas.append(abs(float(b[0]['magnification'])/float(a[0]['magnification'])-1))
   groups.append(dict(profile=profile,target=tol,count=len(pairs),median_on_over_off=statistics.median(b/a for a,b in pairs),sum_on_over_off=sum(b for a,b in pairs)/sum(a for a,b in pairs),accepted=accepted,false_accept=bad,max_flux_change=max(deltas)))
 (P/'strip-gate-summary.json').write_text(json.dumps({'groups':groups},indent=2)+'\n');print(json.dumps(groups,indent=2))
if __name__=='__main__':main()
