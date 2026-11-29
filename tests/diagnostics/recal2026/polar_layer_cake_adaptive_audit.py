"""Independent LD integral with endpoint smoothing and fresh area solvers."""
import json,math,multiprocessing as mp,os,time,warnings
from pathlib import Path
from polar_local_adaptive_check import ROOT
OUT=ROOT/'tests/diagnostics/results/recal2026/polar-geometry-rework'
def calculate(inp,tolerance,queue):
    import VBMicrolensing
    from scipy.integrate import quad,IntegrationWarning
    s,q,rho,x,y,c=[float(inp[k]) for k in ('s','q','rho','time','y','c')]
    norm=math.pi*rho*rho*(1-c/3);calls=0
    def area(radius):
        nonlocal calls
        if radius<=0:return 0.
        calls+=1
        v=VBMicrolensing.VBMicrolensing();v.a1=0;v.Tol=1e-8;v.RelTol=1e-8
        return math.pi*radius*radius*v.BinaryMag(s,q,-x,y,radius,1e-8)
    outer=area(rho)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',IntegrationWarning)
        integral,error=quad(lambda t:area(rho*math.cos(t))*math.cos(t),0,math.pi/2,
            epsabs=norm*tolerance,epsrel=tolerance,limit=200)
    queue.put(dict(value=((1-c)*outer+c*integral)/norm,quadrature_error=c*error/norm,
        integral=integral,outer_area=outer,normalization=norm,area_calls=calls,
        warnings=[str(w.message) for w in caught]))
def main():
    os.sched_setaffinity(0,{0});out=[]
    p=json.loads((ROOT/'tests/diagnostics/results/recal2026/polar-quadrature-rework/contact-consistency-new-holdout/validation.json').read_text())
    for inp in p['inputs']:
        if inp['id'] not in ['fresh-6-1.0','fresh-30-1.0']:continue
        row=dict(id=inp['id'],input=inp,values=[])
        for tol in [1e-6,1e-7]:
            queue=mp.Queue();proc=mp.Process(target=calculate,args=(inp,tol,queue));start=time.monotonic();proc.start();proc.join(30)
            if proc.is_alive():proc.terminate();proc.join();value=dict(reason='timeout',valid=False)
            elif proc.exitcode or queue.empty():value=dict(reason='reference_failed',valid=False)
            else:value=queue.get()
            queue.close();value.update(tolerance=tol,seconds=time.monotonic()-start);row['values'].append(value)
            print(inp['id'],value,flush=True)
        if all('value' in v for v in row['values']):
            a,b=row['values'];row['relative_stability']=abs(a['value']/b['value']-1)
            row['valid']=row['relative_stability']<2e-7 and b['quadrature_error']<2e-7*abs(b['value']) and not b['warnings']
        else:row['valid']=False
        out.append(row);(OUT/'holdout-layer-cake-adaptive.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
