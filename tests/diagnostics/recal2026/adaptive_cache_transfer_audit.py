"""Matched allocator/hash/ownership-transfer ablations, fixed arithmetic."""
import os,json,time,statistics,hashlib,platform,argparse
from pathlib import Path
from .probe_build import activate
ROOT=Path('tests/diagnostics/results/recal2026')
OUT=ROOT/'adaptive-cache-and-transfer-v3'

def main():
    global OUT
    parser=argparse.ArgumentParser();parser.add_argument('--output',default=OUT.name);args=parser.parse_args()
    OUT=ROOT/args.output
    if (OUT/'summary.json').exists() or (OUT/'traces.json').exists():
        raise RuntimeError('preserve completed results: choose a new --output')
    OUT.mkdir(parents=True,exist_ok=True)
    for key in list(os.environ):
        if key.startswith('LCBININT_DIAGNOSTIC_'):os.environ.pop(key)
    for key in ('DIRECTIONAL_ADAPTIVE','LOCAL_ROW_INTERPOLATION','LOCAL_BOUNDARY_STRIPS','LOCAL_VERTICAL_CAPS'):os.environ['LCBININT_DIAGNOSTIC_'+key]='1'
    lc=activate();n=lc._lcbinint
    source=json.loads((ROOT/'native-local-vertical-v8/accuracy.json').read_text())
    oracle=json.loads((ROOT/'directional-adaptive-cost-v2/summary.json').read_text())['rows']
    def identity(r):return tuple(r['input'][k] for k in ('s','q','x','y','rho'))+(r['c'],r['tolerance'])
    bins={identity(r):r['selected_bins'] for r in oracle}
    options={k:lc.Options(source_bins=k,max_source_bins=k,mode=1,point_source_threshold=0.,hexadecapole_threshold=0.,adaptive_hex_threshold=0.) for k in (16,32,64,128,256,512)}
    flags=('DIRECTIONAL_ADAPTIVE','LOCAL_ROW_INTERPOLATION','LOCAL_BOUNDARY_STRIPS','LOCAL_VERTICAL_CAPS')
    def fixed(r):
        for key in flags:os.environ.pop('LCBININT_DIAGNOSTIC_'+key,None)
        i=r['input'];return n.binary_ray_shooting(i['x'],i['y'],s=i['s'],q=1/i['q'],rho=i['rho'],limb_darkening=n.LimbDarkening(r['c'],0),options=options[bins[identity(r)]])
    modes={'baseline':(8192,False,False),'capacity16k':(16384,False,False),'hash':(8192,True,False),'move':(8192,False,True),'hash_move':(8192,True,True),'hash_move16k':(16384,True,True)}
    def setup(mode):
        for key in flags:os.environ['LCBININT_DIAGNOSTIC_'+key]='1'
        capacity,fast,move=modes[mode]
        os.environ['LCBININT_DIAGNOSTIC_CACHE_CAPACITY']=str(capacity)
        for key,on in [('LEGACY_CACHE_HASH',not fast),('DISABLE_SINGLE_CHILD_MOVE',not move)]:
            if on:os.environ['LCBININT_DIAGNOSTIC_'+key]='1'
            else:os.environ.pop('LCBININT_DIAGNOSTIC_'+key,None)
    def call(r,budget=1000000):
        i=r['input'];return n.binary_adaptive_flux(i['x'],i['y'],s=i['s'],q=1/i['q'],rho=i['rho'],limb_darkening=n.LimbDarkening(r['c'],0),initial_bins=16,max_bins=512,absolute_tolerance=r['tolerance'],max_lattice_maps=budget)
    checks=[]
    for r in source:
        setup('baseline');base=call(r)
        for k in ('magnification','error_indicator','history','components','new_lattice_maps','reused_lattice_maps'):
            assert base[k]==r[k],(k,r['input'])
        for mode in modes:
            setup(mode);got=call(r)
            assert got==base,(mode,r['input'],[k for k in base if base[k]!=got[k]])
        setup('hash_move16k');os.environ.pop('LCBININT_DIAGNOSTIC_CACHE_CAPACITY',None)
        assert call(r)==base,('selected defaults',r['input'])
        if r['source']=='main':assert abs(fixed(r)-r['reference'])<=r['tolerance']
        checks.append(dict(input=r['input'],source=r['source'],c=r['c'],tolerance=r['tolerance'],actual_error=abs(base['magnification']-r['reference']),reference=r['reference'],**base))
    # Identical budgeted results, including the last adopted approximation.
    budget_checks=0
    for c in (0,.5,1):
        rs=[r for r in source if r['source']=='main' and r['c']==c and r['tolerance']==1e-4]
        r=max(rs,key=lambda r:r['new_lattice_maps'])
        for budget in (1,256,1024,8192,16384):
            setup('baseline')
            try:base=call(r,budget)
            except Exception as exc:base=(type(exc).__name__,str(exc))
            for mode in ('hash','move','hash_move','hash_move16k'):
                setup(mode)
                try:got=call(r,budget)
                except Exception as exc:got=(type(exc).__name__,str(exc))
                assert got==base,(c,budget,mode)
                budget_checks+=1
    groups=[]
    for tol in (1e-3,1e-4):
        for c in (0,.5,1):
            rs=[r for r in source if r['source']=='main' and r['tolerance']==tol and r['c']==c]
            geo=[(r['input']['s'],r['input']['q']) for r in rs];assert all(a!=b for a,b in zip(geo,geo[1:]+geo[:1]))
            samples={m:[] for m in modes};samples['fixed']=[];names=list(modes)+['fixed']
            for repeat in range(21):
                order=names[repeat%len(names):]+names[:repeat%len(names)]
                if repeat%2:order=order[::-1]
                for mode in order:
                    if mode!='fixed':setup(mode)
                    start=time.perf_counter()
                    for r in rs:
                        if mode=='fixed':fixed(r)
                        else:call(r)
                    samples[mode].append(time.perf_counter()-start)
            med={k:statistics.median(v) for k,v in samples.items()}
            g=dict(tolerance=tol,c=c,count=len(rs),samples=samples,medians=med,ratios={k:v/med['baseline'] for k,v in med.items()},selected_over_fixed=med['hash_move16k']/med['fixed'],baseline_over_fixed=med['baseline']/med['fixed']);groups.append(g)
            print(json.dumps({k:v for k,v in g.items() if k!='samples'}),flush=True)
    summary=dict(groups=groups,count=len(checks),actual_pass=sum(r['actual_error']<=r['tolerance'] for r in checks),exact_all_result_fields=True,budget_checks=budget_checks,native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),host=platform.node(),modes=modes,certified=False,complete_error_model=False,scope='One thread, 21 rotated full batches per profile, changing geometry including batch wrap. All numerical result fields and adaptive histories match baseline exactly; no tolerance or selection policy change.')
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2));(OUT/'accuracy.json').write_text(json.dumps(checks,indent=2))

if __name__=='__main__':main()
