import ctypes as C,json,os,time,statistics,hashlib,platform,subprocess
from pathlib import Path
import VBMicrolensing
P=Path(__file__).resolve().parent;R=P.parent.parent;os.sched_setaffinity(0,{0})
class Out(C.Structure):_fields_=[('mu',C.c_double),('error',C.c_double),('seconds',C.c_double),('samples',C.c_int),('annuli',C.c_int),('converged',C.c_int)]
paths={'natural':R/'evidence/triple_natural_integral_benchmark/kernel.so','common':R/'evidence/triple_contact_common_optimization/final.so','horner':R/'evidence/triple_boundary_prediction/combined.so','budget':R/'evidence/triple_fixed_ld_breakdown/final.so'}
libs={k:C.CDLL(str(p))for k,p in paths.items()}
for l in libs.values():
 l.vbm_create.argtypes=[C.c_int,C.POINTER(C.c_double)];l.vbm_create.restype=C.c_void_p;l.vbm_destroy.argtypes=[C.c_void_p];l.vbm_point.argtypes=[C.c_void_p]+[C.c_double]*5+[C.c_int,C.POINTER(Out)]
base=json.loads((R/'evidence/triple_resultant_degree_reduction/conditions/contact-algebraic-r0.001-u0.0-route0.json').read_text())['case'];g=(C.c_double*9)(*[v for z,m in zip(base['lenses'],base['masses'])for v in (*z,m)])
files=['triple_natural_integral_benchmark/results.json','triple_contact_common_optimization/final-matched.json','triple_boundary_prediction/final-matched.json','triple_fixed_ld_breakdown/final-matched.json'];history=[]
for f in files:
 d=json.loads((R/'evidence'/f).read_text())['rows'];rows=[r for r in d if r['limb']==0 and r['rtol']==.001];history.append(dict(file=f,median_ms=statistics.median(statistics.median(x['cpu_ms']for x in r['samples']['Singlepoly'])for r in rows),rows=[dict(source=r['source'],rho=r['rho'],samples=r['samples']['Singlepoly'])for r in rows]))
conditions=history[0]['rows'];report=dict(history=history,blocks=[],protocol='One unchanged installed VBM DLL, all historical wrappers, CPU0, explicit Singlepoly U rtol1e-3 atol0, separate prepared object per wrapper and input. Interleave wrappers in rotated/reversed order, 4 warmups+24 timed calls per input, four independent repetitions. Record CPU0 scaling_cur_freq before/after every block; this is a sampled proxy, not actual per-call core-cycle measurement. Native wall and thread CPU time both retained. No CPU governor or system setting changes.')
def freq():
 try:return int(Path('/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq').read_text())
 except OSError:return None
for repeat in range(4):
 for condition in conditions:
  handles={k:l.vbm_create(0,g)for k,l in libs.items()};values={k:[]for k in libs};start_frequency=freq()
  for i in range(28):
   order=list(libs);offset=(i+repeat)%len(order);order=order[offset:]+order[:offset]
   if i%2:order=order[::-1]
   for key in order:
    o=Out();t=time.thread_time_ns();libs[key].vbm_point(handles[key],*condition['source'],condition['rho'],0.,.001,0,C.byref(o));cpu=(time.thread_time_ns()-t)/1e6
    if i>=4:values[key].append(dict(cpu_ms=cpu,wall_ms=o.seconds*1000,mu=o.mu,nps=o.samples,annuli=o.annuli))
  end_frequency=freq()
  for k,l in libs.items():l.vbm_destroy(handles[k])
  report['blocks'].append(dict(repeat=repeat,source=condition['source'],rho=condition['rho'],frequency_khz=[start_frequency,end_frequency],samples=values,median_ms={k:statistics.median(x['cpu_ms']for x in v)for k,v in values.items()}));(P/'results.json').write_text(json.dumps(report,indent=2));print(repeat,condition['source'],condition['rho'],report['blocks'][-1]['median_ms'],[start_frequency,end_frequency],flush=True)
(P/'provenance.json').write_text(json.dumps(dict(host=platform.node(),platform=platform.platform(),head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest()for p in [*paths.values(),Path(VBMicrolensing.__file__).parent/'VBMicrolensing.so']},cpuinfo=Path('/proc/cpuinfo').read_text(),governor=Path('/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor').read_text()),indent=2))
