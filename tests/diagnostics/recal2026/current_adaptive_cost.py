"""Current retained-cap route: complete refinement accounting and cache sizing.

Independent truth is consulted only after the actual adaptive run. The stable
truth-passing stage is a retrospective diagnostic, never an acceptance policy.
"""
import os, json, time, statistics, hashlib, platform, argparse
from pathlib import Path
from .probe_build import activate

ROOT=Path('tests/diagnostics/results/recal2026')
OUT=ROOT/'adaptive-current-cost-v3'
FLAGS=('DIRECTIONAL_ADAPTIVE','LOCAL_ROW_INTERPOLATION','LOCAL_BOUNDARY_STRIPS','LOCAL_VERTICAL_CAPS')

def main():
    global OUT
    parser=argparse.ArgumentParser();parser.add_argument('--output',default=OUT.name);args=parser.parse_args()
    OUT=ROOT/args.output
    if (OUT/'summary.json').exists() or (OUT/'traces.json').exists():
        raise RuntimeError('preserve completed results: choose a new --output')
    OUT.mkdir(parents=True,exist_ok=True)
    for key in list(os.environ):
        if key.startswith('LCBININT_DIAGNOSTIC_'):os.environ.pop(key)
    for flag in FLAGS:os.environ['LCBININT_DIAGNOSTIC_'+flag]='1'
    os.environ['LCBININT_DIAGNOSTIC_CACHE_CAPACITY']='8192'
    os.environ['LCBININT_DIAGNOSTIC_LEGACY_CACHE_HASH']='1'
    os.environ['LCBININT_DIAGNOSTIC_DISABLE_SINGLE_CHILD_MOVE']='1'
    lc=activate();n=lc._lcbinint
    source=json.loads((ROOT/'native-local-vertical-v8/accuracy.json').read_text())
    def call(r):
        i=r['input']
        return n.binary_adaptive_flux(i['x'],i['y'],s=i['s'],q=1/i['q'],rho=i['rho'],limb_darkening=n.LimbDarkening(r['c'],0),initial_bins=16,max_bins=512,absolute_tolerance=r['tolerance'],max_lattice_maps=1000000)
    # Identical arithmetic/schedules are required for allocator experiments.
    traces=[]
    for r in source:
        os.environ.pop('LCBININT_DIAGNOSTIC_ADAPTIVE_COST_TRACE',None)
        g=call(r)
        for k in ('magnification','error_indicator','history','components','new_lattice_maps','reused_lattice_maps','cap_trials','cap_adopted'):
            assert g[k]==r[k],(k,r['input'])
        os.environ['LCBININT_DIAGNOSTIC_ADAPTIVE_COST_TRACE']='1'
        start=time.perf_counter();t=call(r);elapsed=time.perf_counter()-start
        for k,v in g.items():assert t[k]==v,(k,r['input'])
        errors=[abs(v-r['reference']) for v in t['history_magnification']]
        stable=next((j for j in range(len(errors)) if max(errors[j:])<=r['tolerance']),None)
        assert stable is not None
        assert len(t['cost_trials'])==t['component_refinements'],(len(t['cost_trials']),t['component_refinements'])
        traces.append(dict(input=r['input'],c=r['c'],tolerance=r['tolerance'],source=r['source'],reference=r['reference'],elapsed=elapsed,actual_errors=errors,stable_passing_stage=stable,refinement_seconds=sum(v[4] for v in t['cost_trials']),retrospective_excess_seconds=sum(v[4] for v in t['cost_trials'] if v[0]>=stable),**t))
    os.environ.pop('LCBININT_DIAGNOSTIC_ADAPTIVE_COST_TRACE',None)
    capacities=[8192,16384,32768,65536]
    exact={}
    for capacity in capacities:
        os.environ['LCBININT_DIAGNOSTIC_CACHE_CAPACITY']=str(capacity)
        for r in source:
            g=call(r)
            for k in ('magnification','error_indicator','history','components','new_lattice_maps','reused_lattice_maps','cap_trials','cap_adopted'):
                assert g[k]==r[k],(capacity,k,r['input'])
        exact[str(capacity)]=len(source)
    groups=[]
    for tol in (1e-3,1e-4):
        for c in (0,.5,1):
            rs=[r for r in source if r['source']=='main' and r['tolerance']==tol and r['c']==c]
            geometry=[(r['input']['s'],r['input']['q']) for r in rs]
            assert all(a!=b for a,b in zip(geometry,geometry[1:]+geometry[:1]))
            samples={str(k):[] for k in capacities}
            samples['trace']=[]
            modes=capacities+['trace']
            for repeat in range(15):
                order=modes[repeat%len(modes):]+modes[:repeat%len(modes)]
                if repeat%2:order=order[::-1]
                for mode in order:
                    os.environ['LCBININT_DIAGNOSTIC_CACHE_CAPACITY']=str(8192 if mode=='trace' else mode)
                    if mode=='trace':os.environ['LCBININT_DIAGNOSTIC_ADAPTIVE_COST_TRACE']='1'
                    else:os.environ.pop('LCBININT_DIAGNOSTIC_ADAPTIVE_COST_TRACE',None)
                    start=time.perf_counter()
                    for r in rs:call(r)
                    samples[str(mode)].append(time.perf_counter()-start)
            med={k:statistics.median(v) for k,v in samples.items()}
            ts=[r for r in traces if r['source']=='main' and r['tolerance']==tol and r['c']==c]
            refine=sum(r['refinement_seconds'] for r in ts);excess=sum(r['retrospective_excess_seconds'] for r in ts)
            # Trace dictionary construction inflates instrumented full calls;
            # denominator is independently measured uninstrumented batch time.
            group=dict(phase_seconds=[sum(r['phase_seconds'][j] for r in ts) for j in range(3)],tolerance=tol,c=c,count=len(rs),samples=samples,medians=med,ratios={k:v/med['8192'] for k,v in med.items()},refinement_seconds=refine,retrospective_excess_seconds=excess,excess_fraction_of_refinement=excess/refine if refine else 0,refinement_fraction_of_uninstrumented_call=refine/med['8192'],excess_fraction_of_uninstrumented_call=excess/med['8192'],cache_entries=[r['cache_entries'] for r in ts],cache_capacities=[r['cache_capacity'] for r in ts])
            groups.append(group);print(json.dumps({k:v for k,v in group.items() if k not in ('samples','cache_entries','cache_capacities')}),flush=True)
    result=dict(groups=groups,exact_allocator_regressions=exact,actual_pass=sum(r['actual_errors'][-1]<=r['tolerance'] for r in traces),count=len(traces),native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),host=platform.node(),certified=False,complete_error_model=False,scope='Full scalar, changing geometry on every call, one thread; fifteen rotated batches. Refinement timer now includes cap candidates and failed cap work. Retrospective excess is not an operational or certified stopping rule. Residual full-call cost is not claimed to be purely scheduling overhead.')
    (OUT/'traces.json').write_text(json.dumps(traces,indent=2))
    (OUT/'summary.json').write_text(json.dumps(result,indent=2))

if __name__=='__main__':main()
