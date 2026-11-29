"""Serial paired stage timings and polar lattice identity checks."""
import argparse,json,os,subprocess,sys,hashlib,re
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    for mode in ('baseline','critical'):
        env=os.environ.copy()
        for key in list(env):
            if key.startswith('LCBININT_'):env.pop(key)
        env.update(LCBININT_PROBE_STATS='1',LCBININT_POLAR_GEOMETRY_GRID='1',LCBININT_CARTESIAN_GEOMETRY_OUTER_GUARD='1',LCBININT_POLAR_SEED_TRACE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        if mode=='critical':env.update(LCBININT_REPRESENTATIVE_PROBES='critical-seeds',LCBININT_CAUSTIC_FACTOR='1')
        with (a.output/(mode+'.log')).open('w') as log:
            subprocess.run([sys.executable,'-m','tests.diagnostics.recal2026.boundary_support_pilot','--build','build-boundary-support','--output',str(a.output/(mode+'.json')),'--topology-matrix','--worker',mode],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        print(mode,'completed',flush=True)
    datasets=[json.loads((a.output/(m+'.json')).read_text()) for m in ('baseline','critical')]
    if datasets[0]['extension_sha256']!=datasets[1]['extension_sha256']:raise RuntimeError('native identity mismatch')
    summary={}
    for mode,d in zip(('baseline','critical'),datasets):
        summary[mode]={}
        for grid in ('cartesian','polar'):
            samples=[r['median'] for r in d['samples'] if r['grid']==grid]
            summary[mode][grid]={'seconds':sum(r['seconds'] for r in samples),'counters':{key:sum(r['counters'][key] for r in samples) for key in ['certified_seconds','representative_count_seconds','certified_solves','polar_fill_seconds','polar_map_queries','polar_fill_cells','polar_seed_positions','cartesian_fill_seconds','cartesian_map_queries']}}
    summary['maximum_relative_value_difference']=max(abs(x-y)/max(abs(x),1) for ba,ca in zip(datasets[0]['samples'],datasets[1]['samples']) for bv,cv in zip(ba['magnifications'],ca['magnifications']) for x,y in zip(bv,cv))
    traces=[]
    for mode in ('baseline','critical'):
        traces.append([dict(re.findall(r'(\w+)=([^\s]+)',line)) for line in (a.output/(mode+'.log')).read_text().splitlines() if line.startswith('POLAR_SEED_TRACE')])
    if len(traces[0])!=len(traces[1]):raise RuntimeError('trace length mismatch')
    keys=['source_x','source_y','rho','nbin','radius','phi_bins','cells','signature','outer_enabled']
    summary['polar_trace_records']=len(traces[0]);summary['polar_lattice_mismatches']=sum(any(b[k]!=c[k] for k in keys) for b,c in zip(*traces))
    summary['native_sha256']=datasets[0]['extension_sha256']
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2));print(summary,flush=True)

if __name__=='__main__':main()
