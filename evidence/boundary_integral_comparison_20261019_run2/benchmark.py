from pathlib import Path
import sys,os,json,time,hashlib
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT/'evidence/kb230598_hmc_gradient_20261019'))
from common import *
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE));os.environ['XDG_CACHE_HOME']=str(HERE/'cache')
import _boundary_integral_bench as direct
from microjax.inverse_ray.lightcurve import _binary_prefilter
from microjax.inverse_ray.cpu.lightcurve import mag_binary_cpu_one_shot_hybrid_lightcurve
DATA=ROOT/'evidence/microjax_cost_breakdown_20261019_run3';v=jnp.asarray(vector);rows=[]
def save():
 (HERE/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
for profile in ['uniform','paper_ld']:
 layout,groups=joint_data(profile)
 for g,data in zip(layout,groups):
  ld=g['ld'];routes=np.load(DATA/(profile+'_'+str(ld)+'_routes.npz'));assert np.array_equal(np.asarray(data[0]),routes['times'])
  for cohort,mask in [('common',routes['microjax_full']&routes['lc_full']),('union',routes['microjax_full']|routes['lc_full'])]:
   key=profile+'_'+str(ld)+'_'+cohort;target=HERE/(key+'.json')
   if target.exists():rows.append(json.loads(target.read_text()));continue
   t=routes['times'][mask];tau=(t-p['t0'])/p['tE'];x=p['u0']*np.sin(p['alpha'])-tau*np.cos(p['alpha']);y=-p['u0']*np.cos(p['alpha'])-tau*np.sin(p['alpha']);w=jnp.asarray(x+1j*y);row={'profile':profile,'ld':ld,'cohort':cohort,'n':len(t)};print('START',key,len(t),flush=True)
   lc=b.LightCurve(options=b.Options(coordinates='vbm',nbin='auto',finite_source_tol=1e-3,finite_source_reltol=1e-3),limb_darkening=b.LimbDarkening.linear(ld));public=lc(t,p,with_diagnostics=True)
   def lc_call(tol=1e-3):return direct.forced(x,y,p['s'],p['q'],p['rho'],ld,tol)
   first=lc_call();good=np.asarray(public.support_required);rel=np.abs(np.asarray(first['mu'])-np.asarray(public.magnifications))/np.abs(np.asarray(public.magnifications));gate={'key':key,'comparison_points':int(good.sum()),'max_relative_difference':float(np.max(rel[good])) if good.any() else None,'forced_converged':int(np.asarray(first['value_converged']).sum())};(HERE/(key+'_gate.json')).write_text(json.dumps(gate,indent=2)+'\n');gate['parity_1e8']=bool(not good.any() or np.max(rel[good])<1e-8);assert not good.any() or np.max(rel[good])<1e-3,gate
   pre=jax.jit(lambda vv,ww:_binary_prefilter(ww,jnp.exp(vv[4]),ld,jnp.exp(vv[0]),jnp.exp(vv[1])));mu,accepted,err,scale=pre(v,w);b.block_tree((mu,accepted,err,scale))
   full=jax.jit(lambda vv,ww,mm,ee,ss:mag_binary_cpu_one_shot_hybrid_lightcurve(ww,mm,jnp.zeros_like(mm,dtype=bool),ee,ss,jnp.exp(vv[4]),s=jnp.exp(vv[0]),q=jnp.exp(vv[1]),u1=ld))
   def micro_call():return full(v,w,mu,err,scale)
   start=time.monotonic();r=micro_call();b.block_tree(r);row['micro_first_seconds']=time.monotonic()-start;assert np.all(np.asarray(r.tier)>=4);samples={'lcbinint':[],'microjax':[]};vals={'lcbinint':[],'microjax':[]};point_seconds=[]
   for rep in range(9):
    for lib in (['lcbinint','microjax'] if rep%2==0 else ['microjax','lcbinint']):
     start=time.perf_counter();out=lc_call() if lib=='lcbinint' else micro_call();b.block_tree(out);elapsed=time.perf_counter()-start;samples[lib].append(elapsed)
     if lib=='lcbinint':A=np.asarray(out['mu']);point_seconds.append(np.asarray(out['seconds']));last_lc=out
     else:A=np.asarray(out.magnification);last_micro=out
     assert np.isfinite(A).all();vals[lib].append(A)
   strict=lc_call(1e-7);reference=np.asarray(strict['mu']);row['seconds']=samples;row['median_seconds']={k:float(np.median(z)) for k,z in samples.items()};row['microjax_over_lcbinint']=row['median_seconds']['microjax']/row['median_seconds']['lcbinint'];row['lc_value_converged']=int(np.asarray(last_lc['value_converged']).sum());row['lc_strict_value_converged']=int(np.asarray(strict['value_converged']).sum());row['lc_coverage_certified']=int(np.asarray(last_lc['coverage_certified']).sum());row['microjax_status_zero']=int((np.asarray(last_micro.status)==0).sum());row['max_relative_error_to_strict_lc']={k:float(np.max(abs(z[-1]-reference)/abs(reference))) for k,z in vals.items()};row['paired_max_relative_difference']=float(np.max(abs(vals['lcbinint'][-1]-vals['microjax'][-1])/abs(vals['lcbinint'][-1])));row['repeat_relative_span']={k:float(np.max(np.ptp(np.asarray(z),axis=0)/abs(z[-1]))) for k,z in vals.items()};row['production_lc_parity']=gate
   np.savez_compressed(HERE/(key+'.npz'),times=t,x=x,y=y,lc_values=np.asarray(vals['lcbinint']),micro_values=np.asarray(vals['microjax']),lc_point_seconds=np.asarray(point_seconds),strict_lc=reference,lc_converged=np.asarray(last_lc['value_converged']),lc_nodes=np.asarray(last_lc['nodes']),micro_tier=np.asarray(last_micro.tier),micro_nodes=np.asarray(last_micro.n_radial_nodes));target.write_text(json.dumps(row,indent=2)+'\n');rows.append(row);save();print('DONE',key,row['median_seconds'],'ratio',row['microjax_over_lcbinint'],flush=True);jax.clear_caches()
(HERE/'completion.json').write_text(json.dumps({'complete':True,'groups':len(rows),'forced_module':str(direct.__file__),'forced_module_sha256':b.digest(direct.__file__),'native_sha256':b.digest(b.lcbinint_native.__file__)},indent=2)+'\n')
