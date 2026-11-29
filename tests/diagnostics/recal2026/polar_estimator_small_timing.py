"""Time the small LD matrix against the frozen polar and freshly timed VBM."""
import csv,json,os,statistics,subprocess,sys,time
from pathlib import Path
import make_polar_adaptive_vbm_six_panel_20261014 as bench
from polar_estimator_small_audit import OUT,ROOT

def vbm_worker(inp):
    import VBMicrolensing
    v=VBMicrolensing.VBMicrolensing();v.a1=float(inp['c']);v.Tol=1e-12
    result=[]
    for goal in [1e-3,1e-4]:
        v.RelTol=goal
        args=[float(inp[k]) for k in ['s','q','time','y','rho']];args[2]*=-1
        v.BinaryMagDark(*args,1e-12)
        measurements=[]
        for _ in range(3):
            start=time.perf_counter_ns();mu=v.BinaryMagDark(*args,1e-12)
            measurements.append((time.perf_counter_ns()-start)*1e-6)
        result.append(dict(target=goal,ms=statistics.median(measurements),magnification=mu))
    print(json.dumps(result),flush=True)

def main():
    os.sched_setaffinity(0,{0});os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
        TMPDIR=str(ROOT/'build-adaptive-production/task-tmp'))
    phase=sys.argv[1];run=OUT/phase;run.mkdir(exist_ok=True)
    bench.RUN=run;command=bench.prepare_runner()
    lines=(OUT/'input.tsv').read_text().splitlines();native={'baseline':[],'candidate':[]}
    for shard,offset in enumerate(range(0,len(lines),8)):
        inp=run/f'{shard:02d}-input.tsv';inp.write_text('\n'.join(lines[offset:offset+8])+'\n')
        order=['baseline','candidate'] if shard%2==0 else ['candidate','baseline']
        for label in order:
            executable=OUT/'baseline-runner' if label=='baseline' else run/'runner'
            raw=run/f'{shard:02d}-{label}.tsv'
            subprocess.run([str(executable),str(inp),str(raw)],check=True,timeout=30)
            with raw.open() as f:native[label].extend(csv.DictReader(f,delimiter='\t'))
    cases=json.loads((OUT/'matrix.json').read_text())['cases'];vbm=[]
    cached=OUT/'fresh-vbm.json'
    if cached.exists():vbm=json.loads(cached.read_text())
    else:
        for i,case in enumerate(cases):
            try:
                proc=subprocess.run([sys.executable,__file__,'vbm',json.dumps(case['input'])],
                    check=True,capture_output=True,text=True,timeout=5)
                vbm.append(dict(index=i,rows=json.loads(proc.stdout)))
            except Exception as exc:vbm.append(dict(index=i,error=str(exc)))
        cached.write_text(json.dumps(vbm,indent=2)+'\n')
    b={(int(r['sample_id']),float(r['target'])):r for r in native['baseline']}
    c={(int(r['sample_id']),float(r['target'])):r for r in native['candidate']}
    v={(r['index'],a['target']):a for r in vbm for a in r.get('rows',[])}
    groups=[]
    for goal in [1e-3,1e-4]:
        ids=list(range(len(cases)));paired=[i for i in ids if (i,goal) in v]
        groups.append(dict(target=goal,conditions=len(ids),vbm_timed=len(paired),
            median_previous_over_candidate=statistics.median(float(b[i,goal]['ms'])/float(c[i,goal]['ms']) for i in ids),
            median_vbm_over_candidate=statistics.median(v[i,goal]['ms']/float(c[i,goal]['ms']) for i in paired),
            candidate_ms=statistics.median(float(c[i,goal]['ms']) for i in ids),
            vbm_ms=statistics.median(v[i,goal]['ms'] for i in paired),
            candidate_false_accepts=sum(c[i,goal]['converged']=='1' and abs(float(c[i,goal]['magnification'])/cases[i]['reference']-1)>goal for i in ids),
            vbm_reference_disagreements=sum(abs(v[i,goal]['magnification']/cases[i]['reference']-1)>goal for i in paired)))
    (run/'timing.json').write_text(json.dumps(dict(groups=groups,native=native,vbm=vbm,compiler_command=command,
        timing='CPU0, one thread, warm1 + median3; native preplanned kernel excludes center roots and initial caustic setup; VBM direct Python binding includes its call overhead; setup and import excluded'),indent=2)+'\n')
    print(json.dumps(groups,indent=2))

if __name__=='__main__':
    if sys.argv[1]=='vbm':vbm_worker(json.loads(sys.argv[2]))
    else:main()
