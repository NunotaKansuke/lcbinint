"""Alternate frozen-before and shared-moment adaptive binaries on identical inputs."""
import os,json,csv,subprocess,statistics,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
STEM=os.environ.get('LCBININT_BENCH_STEM','adaptive-moment')
P=ROOT/'tests/diagnostics/results/recal2026/correction-accuracy-cost-20261013'
def main():
 os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
 command=json.loads((P/'provenance.json').read_text())['build_commands']['corrected']
 command.insert(1,'-DRELATIVE_SINGLE_PASS');command[command.index('-o')+1]=str(P/'runner-adaptive-after');subprocess.run(command,check=True)
 for rep in range(5):
  for mode in (['before','after'] if rep%2==0 else ['after','before']):
   env=os.environ.copy();flag=env.get('LCBININT_BENCH_RUNTIME_FLAG');enable=env.get('LCBININT_BENCH_ENABLE_FLAG')
   exe=P/f'runner-adaptive-{mode}'
   if flag or enable:
    exe=P/'runner-adaptive-after'
    for item in (flag or '').split(','):
     if not item:continue
     if mode=='before':env[item]='1'
     else:env.pop(item,None)
    if enable:
     if mode=='after':env[enable]='1'
     else:env.pop(enable,None)
     if enable=='LCBININT_DIAGNOSTIC_DEFER_LATTICE_CACHE':
      if mode=='before':env['LCBININT_DIAGNOSTIC_DISABLE_DEFER_LATTICE_CACHE']='1'
      else:env.pop('LCBININT_DIAGNOSTIC_DISABLE_DEFER_LATTICE_CACHE',None)
   subprocess.run([str(exe),str(P/'input.tsv'),str(P/f'{STEM}-{mode}-{rep}.tsv'),'adaptive'],env=env,check=True)
  print('completed repeat',rep,flush=True)
 inputs={str(i['sample_id']):i for i in json.loads((P/'inputs.json').read_text())};rows={}
 for mode in ['before','after']:
  for rep in range(5):
   for r in csv.DictReader((P/f'{STEM}-{mode}-{rep}.tsv').open(),delimiter='\t'):rows[(mode,rep,r['sample_id'],r['target'])]=r
 groups=[]
 for profile in ['uniform','linear']:
  for tol in ['0.001','0.0001']:
   ratios=[];total=[];exact=True;accepted=0;bad=0
   for k,i in inputs.items():
    if i['profile']!=profile:continue
    aa=[rows[('before',rep,k,tol)] for rep in range(5)];bb=[rows[('after',rep,k,tol)] for rep in range(5)]
    a=statistics.median(float(r['ms']) for r in aa);b=statistics.median(float(r['ms']) for r in bb);ratios.append(b/a);total.append((a,b))
    for x,y in zip(aa,bb):
     for f in ['magnification','indicator','maps','refinements','converged','stop_reason']:exact=exact and x[f]==y[f]
    accepted+=int(bb[0]['converged']);bad+=int(bb[0]['converged']) and abs(float(bb[0]['magnification'])/i['reference']-1)>float(tol)
   groups.append(dict(profile=profile,target=tol,count=len(total),median_new_over_old=statistics.median(ratios),sum_new_over_old=sum(b for a,b in total)/sum(a for a,b in total),outputs_exact=exact,accepted=accepted,false_accept=bad))
 result=dict(groups=groups,repetitions=5,cpu=min(os.sched_getaffinity(0)),inputs_sha256=hashlib.sha256((P/'input.tsv').read_bytes()).hexdigest(),timing='Each binary warms each target and records median of three native calls; five alternating batches; roots and caustic construction excluded; initial16 retained relative normalization.')
 (P/f'{STEM}-summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
