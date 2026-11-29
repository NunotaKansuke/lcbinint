import ctypes as C
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import time

import VBMicrolensing

P = Path(__file__).resolve().parent
R = P.parent.parent
os.sched_setaffinity(0, {0})

class Output(C.Structure):
    _fields_ = [('mu', C.c_double), ('error', C.c_double),
                ('seconds', C.c_double), ('samples', C.c_int),
                ('annuli', C.c_int), ('converged', C.c_int)]

lib = C.CDLL(str(P / 'kernel.so'))
lib.algebraic_create.argtypes = [C.POINTER(C.c_double)]
lib.algebraic_create.restype = C.c_void_p
lib.vbm_create.argtypes = [C.c_int, C.POINTER(C.c_double)]
lib.vbm_create.restype = C.c_void_p
for prefix in ['algebraic', 'vbm']:
    getattr(lib, prefix + '_point').argtypes = [C.c_void_p] + [C.c_double]*5 + [C.c_int, C.POINTER(Output)]
    getattr(lib, prefix + '_destroy').argtypes = [C.c_void_p]
router = C.CDLL(str(R / 'evidence/triple_hex_route_audit/router.so'))
router.create.argtypes = [C.POINTER(C.c_double), C.c_double, C.c_double]
router.create.restype = C.c_void_p
router.evaluate.argtypes = [C.c_void_p] + [C.c_double]*3 + [C.POINTER(C.c_double)]
router.destroy.argtypes = [C.c_void_p]
router.reason.restype = C.c_char_p

base = json.loads((R / 'evidence/triple_resultant_degree_reduction/conditions/contact-algebraic-r0.001-u0.0-route0.json').read_text())['case']
geometry = (C.c_double*9)(*[v for z, m in zip(base['lenses'], base['masses']) for v in (*z, m)])
engines = ['algebraic', 'Singlepoly', 'Multipoly', 'Nopoly', 'floodfill']
method_ids = {'Singlepoly': 0, 'Multipoly': 1, 'Nopoly': 2}
report = dict(status='RUNNING', protocol='One triple geometry, twelve source disks: rho .075/.15/.3, centers (.07,.15),(.10,.15),(.13,.15),(.10,.18). U/linear LD u=.5; relative tolerance 1e-3/1e-4, absolute tolerance zero. Every condition screened with unmodified normal router. Separate persistent prepared state per engine and condition. First call recorded, then 3 warmups and 9 timed identical-point calls, rotating/reversing engine order, CPU0, thread CPU ms. Algebraic includes source support plus integration; floodfill includes center point and normal routing plus Cartesian floodfill. Geometry construction excluded for all. VBM MultiMag/MultiMagDark direct finite-source APIs, explicit Singlepoly/Multipoly/Nopoly, Tol=0, linear LD, a2=0. No gradient timings.', rows=[], references=[], excluded=[])

def save():
    (P / 'results.json').write_text(json.dumps(report, indent=2, allow_nan=False))

def create(engine, limb, tol):
    if engine == 'algebraic':
        return lib.algebraic_create(geometry)
    if engine == 'floodfill':
        return router.create(geometry, limb, tol)
    return lib.vbm_create(method_ids[engine], geometry)

def destroy(engine, handle):
    if engine == 'floodfill':
        router.destroy(handle)
    else:
        getattr(lib, ('algebraic' if engine == 'algebraic' else 'vbm') + '_destroy')(handle)

def call(engine, handle, source, rho, limb, tol):
    start = time.thread_time_ns()
    if engine == 'floodfill':
        out = (C.c_double*32)()
        router.evaluate(handle, *source, rho, out)
        result = dict(mu=out[1], error=out[2], converged=int(out[3]), method=int(out[0]), reason=router.reason().decode(), samples=out[5], annuli=None)
    else:
        out = Output()
        getattr(lib, ('algebraic' if engine == 'algebraic' else 'vbm') + '_point')(handle, *source, rho, limb, tol, int(limb != 0), C.byref(out))
        result = {k: getattr(out, k) for k, _ in Output._fields_}
    result['cpu_ms'] = (time.thread_time_ns() - start) / 1e6
    return {k: None if isinstance(v, float) and not math.isfinite(v) else v for k, v in result.items()}

for rho in [.075, .15, .3]:
    for source in [[.07, .15], [.10, .15], [.13, .15], [.10, .18]]:
        for limb in [0., .5]:
            references = {}
            for engine in ['algebraic', 'Singlepoly', 'Multipoly', 'Nopoly']:
                values = []
                for tol in [1e-6, 1e-7]:
                    handle = create(engine, limb, tol)
                    values.append(call(engine, handle, source, rho, limb, tol))
                    destroy(engine, handle)
                references[engine] = values
            ref_id = len(report['references'])
            report['references'].append(dict(source=source, rho=rho, limb=limb, results=references))
            save()
            for tol in [.001, .0001]:
                screen = create('floodfill', limb, tol)
                route = call('floodfill', screen, source, rho, limb, tol)
                destroy('floodfill', screen)
                if route['method'] not in [2, 3, 4]:
                    report['excluded'].append(dict(source=source, rho=rho, limb=limb, rtol=tol, route=route))
                    save()
                    continue
                handles = {e: create(e, limb, tol) for e in engines}
                first = {e: call(e, handles[e], source, rho, limb, tol) for e in engines}
                samples = {e: [] for e in engines}
                for i in range(12):
                    order = engines[i % 5:] + engines[:i % 5]
                    if i % 2:
                        order = order[::-1]
                    for engine in order:
                        result = call(engine, handles[engine], source, rho, limb, tol)
                        if i >= 3:
                            samples[engine].append(result)
                for e in engines:
                    destroy(e, handles[e])
                summaries = {}
                for e, observations in samples.items():
                    last = observations[-1]
                    summaries[e] = dict(median_cpu_ms=statistics.median(v['cpu_ms'] for v in observations), mu=last['mu'], converged=last['converged'], error=last['error'], annuli=sorted(set(v['annuli'] for v in observations)), nonfinite=sum(v['mu'] is None for v in observations), relative_differences_to_tight={k: None if last['mu'] is None or v[-1]['mu'] is None else abs(last['mu']-v[-1]['mu'])/abs(v[-1]['mu']) for k,v in references.items()})
                row = dict(source=source, rho=rho, limb=limb, rtol=tol, reference_id=ref_id, route=route, first=first, samples=samples, summary=summaries)
                report['rows'].append(row)
                save()
                print(source, rho, limb, tol, 'route', route['method'], {e: round(s['median_cpu_ms'], 4) for e,s in summaries.items()}, flush=True)
report['status'] = 'COMPLETE'
save()
paths = [P/'kernel.cpp', P/'kernel.so', R/'evidence/triple_hex_route_audit/router.cpp', R/'evidence/triple_hex_route_audit/router.so', Path(VBMicrolensing.__file__).parent/'VBMicrolensing.so', R/'build-triple-native/liblcbinint_magnification.a']
paths += list((R/'src/lcbinint/magnification/algebraic_boundary/triple').glob('*.hpp'))
provenance = dict(host=platform.node(), platform=platform.platform(), cwd=str(R), head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(), branch=subprocess.check_output(['git','branch','--show-current'],cwd=R,text=True).strip(), hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}, command='OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 /home/nunota/.miniconda3/envs/myenv/bin/python evidence/triple_natural_integral_benchmark/run.py')
(P/'provenance.json').write_text(json.dumps(provenance,indent=2))
