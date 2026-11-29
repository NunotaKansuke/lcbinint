"""Independent LD layer-cake quadrature for unconverged VBM Dark references.

Each reference is bounded to 30 seconds and timeout is reported as unresolved.
"""
import json
import argparse
import math
import multiprocessing as mp
from polar_maturity_validation import OUT
import VBMicrolensing
from scipy.integrate import quad

def calculate(inp, queue):
    s,q,rho,x,y,c = [float(inp[k]) for k in ('s','q','rho','time','y','c')]
    v = VBMicrolensing.VBMicrolensing()
    v.a1 = 0
    v.Tol = 1e-9
    v.RelTol = 1e-9
    cache = {}
    def area(radius):
        if radius == 0:
            return 0.
        if radius not in cache:
            cache[radius] = math.pi*radius*radius*v.BinaryMag(s,q,-x,y,radius,1e-9)
        return cache[radius]
    norm = math.pi*rho*rho*(1-c/3)
    outer = area(rho)
    def integrand(t):
        return area(rho*math.sqrt(max(0.,1-t*t)))
    first,err1 = quad(integrand,0,1,epsabs=norm*1e-8,epsrel=1e-8,limit=100)
    second,err2 = quad(integrand,0,1,epsabs=norm*1e-9,epsrel=1e-9,limit=150)
    coarse = ((1-c)*outer+c*first)/norm
    fine = ((1-c)*outer+c*second)/norm
    stability = abs(coarse/fine-1)
    queue.put(dict(coarse=coarse,fine=fine,relative_stability=stability,
        quadrature_indicator=c*err2/norm,uniform_radii=len(cache),
        valid=stability<2e-7 and c*err2/norm < 2e-7*abs(fine)))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ids',nargs='*',default=[])
    args = parser.parse_args()
    saved = json.loads((OUT/'validation.json').read_text())
    inputs = {(r['cohort'],str(r['geom_id'])):r for r in saved['inputs']}
    output = OUT/'reference-refinements.json'
    updates = {(r['cohort'],str(r['id'])):r for r in json.loads(output.read_text())} if output.exists() else {}
    for ref in saved['references']:
        key = ref['cohort'],str(ref['id'])
        if args.ids:
            if str(ref['id']) not in args.ids:
                continue
        elif ref['valid'] or key in updates:
            continue
        inp = inputs[ref['cohort'],str(ref['id'])]
        queue = mp.Queue()
        process = mp.Process(target=calculate,args=(inp,queue))
        process.start()
        try:
            process.join(30)
            if process.is_alive():
                process.terminate()
                process.join()
                result = dict(valid=False,reason='reference_timeout')
            elif process.exitcode != 0 or queue.empty():
                result = dict(valid=False,reason='reference_failed')
            else:
                result = queue.get()
        finally:
            if process.is_alive():
                process.terminate()
                process.join()
            queue.close()
        update = dict(id=ref['id'],cohort=ref['cohort'],old=ref,method='uniform_area_layer_cake',**result)
        updates[key] = update
        print(ref['id'],update,flush=True)
        output.write_text(json.dumps(list(updates.values()),indent=2))

if __name__ == '__main__':
    main()
