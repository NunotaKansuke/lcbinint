"""Counterbalanced paired-LD public-API timings; one library per process."""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location('pinned_api_benchmark', ROOT/'evidence/library_comparison_rerun_20261018/benchmark.py')
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)
np, jax, jnp = b.np, b.jax, b.jnp
ORDER = b.PARAM_ORDER
REPETITIONS = 7
SYNCHRONIZE = True

def save(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    temp.replace(path)

def elapsed_call(fn):
    start = time.perf_counter_ns()
    value = fn()
    if SYNCHRONIZE:
        b.block_tree(value)
    return value, (time.perf_counter_ns()-start)/1e6

def array_metadata():
    result = {}
    for name, module in list(sys.modules.items()):
        if name.split('.')[0] not in {'lcbinint','lcbinint_jax','microlux','microjax','autodiff_vbm','VBMicrolensing'}:
            continue
        filename = getattr(module, '__file__', None)
        if filename and Path(filename).is_file():
            result[name] = {'path':str(Path(filename).resolve()), 'sha256':b.digest(filename)}
    return result

def prepare_library(lib):
    if lib not in {'microlux','microjax','autodiff_vbm'}:
        return None
    ad = b.AutodiffVBM()
    ad.Tol = ad.RelTol = 1e-3
    def function(p,t,ld):
        if lib == 'microlux':
            return b.microlux_model.binary_mag(p[6],p[2],jnp.exp(p[5]),jnp.exp(p[4]),jnp.exp(p[1]),jnp.exp(p[0]),p[3]*180/jnp.pi,t,tol=1e-3,retol=1e-3,limb_darkening_coeff=ld)
        if lib == 'microjax':
            tau=(t-p[6])*jnp.exp(-p[5])
            w=-p[2]*jnp.sin(p[3])+tau*jnp.cos(p[3])+1j*(p[2]*jnp.cos(p[3])+tau*jnp.sin(p[3]))
            return b.microjax_mag_binary(w,jnp.exp(p[4]),s=jnp.exp(p[0]),q=jnp.exp(p[1]),u1=ld,backend='cpu')
        return ad.BinaryLightCurve(p,t,a1=ld)[0]
    def aux(p,t,ld):
        value=function(p,t,ld)
        return value,value
    return jax.jit(function,static_argnums=(2,)),jax.jit(jax.jacfwd(aux,argnums=0,has_aux=True),static_argnums=(2,))

def decode(lib, mode, result, params):
    arrays = {}
    if lib == 'lcbinint':
        arrays['value']=np.asarray(result.magnifications).reshape(-1)
        arrays['status']=np.asarray(result.status)
        arrays['value_converged']=np.asarray(result.value_converged)
        if result.support_certified is not None:
            arrays['support_certified']=np.asarray(result.support_certified)
        if mode == 'gradient':
            expected=('t0','u0','tE','alpha','rho','q','s')
            index=[tuple(result.gradient_parameters).index(name) for name in expected]
            physical=np.asarray(result.gradients)[:,index]
            valid=np.asarray(result.gradient_valid,dtype=bool)
            if valid.ndim==1:valid=np.broadcast_to(valid[:,None],physical.shape)
            else:valid=valid[:,index]
            order=[6,5,1,3,4,2,0]
            arrays['gradient']=physical[:,order]*np.asarray([params['s'],params['q'],1.,1.,params['rho'],params['tE'],1.])
            arrays['gradient_valid']=valid[:,order]
    elif lib == 'vbm':
        arrays['value']=np.asarray(result[0]).reshape(-1)
    elif mode == 'gradient':
        g,value=result
        arrays['value']=np.asarray(value).reshape(-1)
        arrays['gradient']=np.asarray(g).reshape(-1,7)
    else:
        arrays['value']=np.asarray(result).reshape(-1)
    return arrays

def one_case(case, lib, functions, cohort, batch_id, graph_tags):
    target=HERE/'shards'/case['id']/lib
    target.mkdir(parents=True,exist_ok=True)
    if (target/'result.json').exists():
        return
    params=case['params'];times=np.asarray(case['times'],dtype=np.float64)
    vector=b.parameter_vector(params)
    if lib in {'microlux','microjax'}:
        vector=vector.copy();vector[3]+=np.pi
    native_vector=vector.tolist()
    p_jax=jnp.asarray(vector);t_jax=jnp.asarray(times)
    calls={};curves={};modes=['value'] if lib=='vbm' else ['value','gradient']
    for profile,limb in cohort['profiles'].items():
        if lib=='lcbinint':
            curve=b.LightCurve(options=b.Options(coordinates='vbm',nbin='auto',finite_source_tol=1e-3,finite_source_reltol=1e-3),limb_darkening=b.LimbDarkening.linear(limb))
            assert curve.options.finite_source_backend=='algebraic_boundary'
            curves[profile]=curve
            for mode in modes:
                calls[f'{profile}/{mode}']=lambda c=curve,m=mode:c(times,params,with_gradient=m=='gradient')
        elif lib=='vbm':
            curve=b.VBM();curve.Tol=curve.RelTol=1e-3;curve.a1=limb;curve.a2=0.
            calls[f'{profile}/value']=lambda c=curve:c.BinaryLightCurve(native_vector,times)
        else:
            ld=limb if (limb or lib=='microjax') else None
            for mode,fn in zip(modes,functions):
                calls[f'{profile}/{mode}']=lambda f=fn,l=ld:f(p_jax,t_jax,l)
    timing={};samples={key:[] for key in calls};raw={'times':times};numeric_samples={key:[] for key in calls};last={}
    first_order=list(calls)
    status=HERE/f'worker-{batch_id}-{lib}.json'
    started=time.time()
    def progress(phase):
        save(status,{'pid':os.getpid(),'case':case['id'],'library':lib,'phase':phase,'case_started_unix':started,'updated_unix':time.time()})
    for key in first_order:
        progress('first/'+key)
        result,ms=elapsed_call(calls[key])
        tag=(len(times),key)
        timing[key]={'first_call_ms':ms,'first_graph_for_shape_profile':lib in {'microlux','microjax','autodiff_vbm'} and tag not in graph_tags,'steady_samples_ms':[]}
        graph_tags.add(tag)
        last[key]=decode(lib,key.split('/')[1],result,params)
    for key in reversed(first_order):
        progress('warm/'+key)
        result,ms=elapsed_call(calls[key]);timing[key]['second_warm_ms']=ms
    orders=[]
    for repetition in range(REPETITIONS):
        base=first_order if repetition<4 else list(reversed(first_order))
        offset=repetition%len(base)
        order=base[offset:]+base[:offset];orders.append(order)
        for key in order:
            progress(f'steady-{repetition}/'+key)
            result,ms=elapsed_call(calls[key]);samples[key].append(ms)
            last[key]=decode(lib,key.split('/')[1],result,params)
            numeric_samples[key].append(last[key])
    for key,parts in last.items():
        prefix=key.replace('/','__')
        for name,array in parts.items():raw[f'{name}__{prefix}']=array
        for name in ('value','gradient'):
            if name in parts:raw[f'{name}_samples__{prefix}']=np.stack([item[name] for item in numeric_samples[key]])
        values=np.asarray(samples[key]);timing[key].update(steady_samples_ms=values.tolist(),steady_median_ms=float(np.median(values)),steady_q25_ms=float(np.quantile(values,.25)),steady_q75_ms=float(np.quantile(values,.75)),repetitions=REPETITIONS)
    if lib=='lcbinint':
        for profile,curve in curves.items():
            progress('diagnostics/'+profile)
            diag=curve(times,params,with_gradient=True,with_diagnostics=True).diagnostics
            for key in ('finite_source_method','integrator_backend','gradient_stop','stop'):
                if key in diag:raw[f'diagnostic__{profile}__{key}']=np.asarray(diag[key])
    np.savez_compressed(target/'raw.npz',**raw)
    result={'geometry':case['id'],'library':lib,'profiles':cohort['profiles'],'params':params,'n_epochs':len(times),'timing':timing,'round_order':orders,'batch_id':batch_id,'pid':os.getpid(),'input_sha256':b.digest(HERE/'inputs.json'),'worker_sha256':b.digest(__file__),'base_helper_sha256':b.digest(ROOT/'evidence/library_comparison_rerun_20261018/benchmark.py'),'cpu_affinity':sorted(os.sched_getaffinity(0)),'native_lcbinint_sha256':b.digest(b.lcbinint_native.__file__),'loaded_modules':array_metadata(),'software_versions':{name:b.metadata.version(name) for name in ['numpy','jax','jaxlib','microlux','microjaxx','autodiff-vbm','VBMicrolensing']},'python_version':sys.version,'synchronization':'JAX outputs only; native calls are synchronous','value_gradient_parameter_order':ORDER,'finished_unix':time.time()}
    save(target/'result.json',result)
    progress('completed')
    print('DONE',case['id'],lib,{k:v['steady_median_ms'] for k,v in timing.items()},flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--library',required=True);parser.add_argument('--cases',required=True);parser.add_argument('--batch-id',required=True);args=parser.parse_args()
    global SYNCHRONIZE
    SYNCHRONIZE=args.library in {'microlux','microjax','autodiff_vbm'}
    cohort=json.loads((HERE/'inputs.json').read_text());by_id={c['id']:c for c in cohort['cases']}
    functions=prepare_library(args.library);tags=set()
    for name in args.cases.split(','):
        print('START',name,args.library,flush=True)
        one_case(by_id[name],args.library,functions,cohort,args.batch_id,tags)
if __name__=='__main__':main()
