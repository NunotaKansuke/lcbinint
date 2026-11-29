"""Matched warm-geometry seed-only timing; lattice proof is separate."""
import argparse, hashlib, json, os, re, subprocess, sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    datasets={}
    for mode in ('baseline','critical','certified'):
        env={k:v for k,v in os.environ.items() if not k.startswith('LCBININT_')}
        env.update(LCBININT_PROBE_STATS='1',LCBININT_POLAR_GEOMETRY_GRID='1',LCBININT_CARTESIAN_GEOMETRY_OUTER_GUARD='1',LCBININT_POLAR_SEED_TRACE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        if mode!='baseline':env.update(LCBININT_REPRESENTATIVE_PROBES='critical-seeds',LCBININT_CAUSTIC_FACTOR='1')
        if mode=='certified':env['LCBININT_CRITICAL_SUPPORT_CERTIFICATE']='1'
        worker='baseline' if mode=='baseline' else 'critical'
        with (a.output/(mode+'.log')).open('w') as log:
            subprocess.run([sys.executable,'-m','tests.diagnostics.recal2026.boundary_support_pilot','--build','build-boundary-support','--output',str(a.output/(mode+'.json')),'--topology-matrix','--worker',worker],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        datasets[mode]=json.loads((a.output/(mode+'.json')).read_text())
        print(mode,'finished',flush=True)
    signatures={d['extension_sha256'] for d in datasets.values()}
    if len(signatures)!=1:raise RuntimeError('native changed')
    base=datasets['baseline']['samples'];summary=dict(native_sha256=signatures.pop(),epoch_mode_pairs=sum(x['epochs']*len(x['replicates']) for x in base),scope='Continuous physical seed certificate; no global lattice or area error certificate')
    for mode,d in datasets.items():
        rows=d['samples']
        fields=('s','q','rho','grid','nbin','epochs')
        if [[x[f] for f in fields] for x in rows]!=[[x[f] for f in fields] for x in base]:raise RuntimeError('input mismatch')
        summary[mode]=dict(maximum_relative_difference=max(abs(x-y)/max(abs(x),1) for b,c in zip(base,rows) for bv,cv in zip(b['magnifications'],c['magnifications']) for x,y in zip(bv,cv)),grids={})
        for grid in ('cartesian','polar'):
            median=[r['median'] for r in rows if r['grid']==grid]
            keys=('certified_solves','certified_seconds','critical_support_calls','critical_support_proven','critical_support_unresolved','critical_support_seconds','critical_support_phase_queries','critical_centre_solves',grid+'_fill_seconds',grid+'_map_queries')
            summary[mode]['grids'][grid]=dict(seconds=sum(r['seconds'] for r in median),counters={k:sum(r['counters'][k] for r in median) for k in keys})
    traces={mode:[dict(re.findall(r'(\w+)=([^\s]+)',line)) for line in (a.output/(mode+'.log')).read_text().splitlines() if line.startswith('POLAR_SEED_TRACE')] for mode in datasets}
    keys=('source_x','source_y','rho','nbin','radius','phi_bins','cells','signature','outer_enabled')
    for mode in ('critical','certified'):
        if len(traces[mode])!=len(traces['baseline']):raise RuntimeError('trace count changed')
        summary[mode]['polar_lattice_records']=len(traces[mode]);summary[mode]['polar_lattice_mismatches']=sum(any(b[k]!=c[k] for k in keys) for b,c in zip(traces['baseline'],traces[mode]))
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2));print(summary,flush=True)

if __name__=='__main__':main()
