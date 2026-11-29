"""Resumable LD reference from independently polished image-boundary areas."""
import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import resource
import time

os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
from polar_local_adaptive_check import ROOT
from polar_uniform_green_reference import calculate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--orders', type=int, nargs='+', default=[16, 32, 64])
    parser.add_argument('--seconds', type=int, default=1800)
    parser.add_argument('--breakpoints', type=Path)
    parser.add_argument('--input-json', type=Path)
    parser.add_argument('--case-indices', type=int, nargs='+', default=[0,45])
    parser.add_argument('--coefficients', type=float, nargs='+', default=[.75,1.])
    parser.add_argument('--native',type=Path,help='Frozen native image proposals; independently polished')
    parser.add_argument('--quadrature-epsabs',type=float,default=1e-5)
    args = parser.parse_args()
    os.sched_setaffinity(0, {0})
    os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    resource.setrlimit(resource.RLIMIT_AS, (2*1024**3, 2*1024**3))
    import numpy as np
    original = ROOT/'tests/diagnostics/results/recal2026/polar-quadrature-rework/' \
        'witnessed-ld-extreme-20261015/validation.json'
    inputs = json.loads((args.input_json or original).read_text())['inputs']
    cases=[]
    for index in args.case_indices:
        inp=dict(inputs[index])
        inp['id']=str(inp.get('id',inp.get('geom_id')))
        for key in ('s','q','rho','time','y','c'):
            inp[key]=float(inp[key])
        cases.append(inp)
    identity = dict(inputs=cases, orders=args.orders,
        method='mp50 Green area, then Gauss-Legendre layer-cake LD integral',
        reference_code_sha256=hashlib.sha256((ROOT/'tests/diagnostics/recal2026/'
            'polar_uniform_green_reference.py').read_bytes()).hexdigest(),
        native_proposals_sha256=hashlib.sha256((args.native or next((ROOT/'build-adaptive-production')
            .glob('_lcbinint*.so'))).read_bytes()).hexdigest())
    if args.coefficients != [.75,1.]:
        identity['coefficients']=args.coefficients
    if args.quadrature_epsabs!=1e-5:identity['quadrature_epsabs']=args.quadrature_epsabs
    breakpoints=json.loads(args.breakpoints.read_text()) if args.breakpoints else {}
    if args.breakpoints:
        identity['breakpoints_sha256']=hashlib.sha256(args.breakpoints.read_bytes()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output/'checkpoint.json'
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text())
        if state['identity'] != identity:
            raise RuntimeError('reference identity changed; use another output directory')
    else:
        state = dict(identity=identity, areas={}, integrals=[], certified=False)
    started = time.monotonic()

    def save(status):
        state.update(status=status, seconds=time.monotonic()-started, pid=os.getpid())
        stage = checkpoint.with_suffix('.new')
        stage.write_text(json.dumps(state, indent=2)+'\n')
        stage.replace(checkpoint)

    def area(inp, radius):
        key = inp['id']+':'+float(radius).hex()
        if key not in state['areas']:
            if time.monotonic()-started >= args.seconds:
                save('wall_limit')
                raise TimeoutError('campaign wall time limit')
            request = dict(inp, rho=radius, c=0.)
            request['quadrature_epsabs']=args.quadrature_epsabs
            if args.native:request['native_path']=str(args.native.resolve())
            if inp['id'] in breakpoints:
                from polar_green_critical_radii import critical_contact_angles
                extrema=breakpoints[inp['id']]['extrema']
                # Different distance extrema can locate the same contact.
                # Avoid artificial subintervals below the quadrature's
                # float angle resolution, while retaining the wide angle.
                unique={float(t):t for extremum in extrema
                    for t in critical_contact_angles(inp,radius,extremum,extrema)}
                request['critical_contact_angles']=[unique[k] for k in sorted(unique)]
            queue = mp.Queue()
            worker = mp.Process(target=calculate, args=(request, queue))
            worker.start()
            deadline = time.monotonic()+min(120, args.seconds-(time.monotonic()-started))
            result = None
            # Drain before joining so a large result cannot block the worker
            # on its multiprocessing queue feeder at process shutdown.
            while time.monotonic() < deadline:
                try:
                    result = queue.get(timeout=1)
                    break
                except Exception:
                    if not worker.is_alive():
                        break
            if result is None:
                if worker.is_alive():
                    worker.terminate()
                worker.join()
                queue.close()
                save('reference_failed')
                raise RuntimeError('uniform reference failed or timed out: '+key)
            worker.join(5)
            if worker.is_alive():
                worker.terminate(); worker.join()
                raise RuntimeError('reference worker did not finish')
            queue.close()
            fine = result['values'][-1]
            if fine['warnings'] or fine['quadrature_indicator']/abs(fine['value']) > 2e-8:
                state['failed_reference']=dict(key=key,input=request,result=result)
                save('reference_failed')
                raise RuntimeError('uniform reference quadrature not resolved: '+key)
            state['areas'][key] = dict(radius=radius, result=result,
                reference_code_sha256=identity['reference_code_sha256'],
                critical_contact_angles=request.get('critical_contact_angles',[]))
            save('running')
            print('area', inp['id'], len(state['areas']), radius, flush=True)
        entry = state['areas'][key]
        return math.pi*radius**2*entry['result']['values'][-1]['value']

    save('running')
    for inp in cases:
        outer = area(inp, inp['rho'])
        for order in args.orders:
            if any(r['id']==inp['id'] and r['order']==order for r in state['integrals']):
                continue
            nodes, weights = np.polynomial.legendre.leggauss(order)
            integral = 0.
            edges=sorted({0.,math.pi/2}|{math.acos(r['radius']/inp['rho'])
                for r in breakpoints.get(inp['id'],{}).get('extrema',[])})
            for lo,hi in zip(edges,edges[1:]):
                for node, weight in zip(nodes, weights):
                    theta=.5*(lo+hi)+.5*(hi-lo)*float(node)
                    integral += .5*(hi-lo)*float(weight)*area(inp, inp['rho']*math.cos(theta))*math.cos(theta)
            values = {str(c): ((1-c)*outer+c*integral)/
                      (math.pi*inp['rho']**2*(1-c/3)) for c in args.coefficients}
            row = dict(id=inp['id'], order=order, values=values)
            previous = [r for r in state['integrals'] if r['id']==inp['id']]
            if previous:
                row['relative_change'] = max(abs(values[c]/previous[-1]['values'][c]-1)
                                             for c in values)
            state['integrals'].append(row)
            save('running')
            print('integral', json.dumps(row), flush=True)
    save('generated')
    print('generated; convergence and physical acceptance still require review', flush=True)


if __name__ == '__main__':
    main()
