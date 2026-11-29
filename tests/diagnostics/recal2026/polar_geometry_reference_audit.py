"""Bounded independent uniform-area layer-cake check of known discrepancies."""
import csv,json,math,multiprocessing as mp,os,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'tests/diagnostics/results/recal2026/polar-geometry-rework'
def calculate(inp,tolerance,queue):
    import VBMicrolensing
    from scipy.integrate import quad
    v=VBMicrolensing.VBMicrolensing();v.a1=0;v.Tol=1000*tolerance;v.RelTol=tolerance
    s,q,rho,x,y,c=[float(inp[k]) for k in ('s','q','rho','time','y','c')]
    norm=math.pi*rho*rho*(1-c/3);calls=0
    def area(radius):
        nonlocal calls
        if radius==0:return 0.
        calls+=1
        return math.pi*radius*radius*v.BinaryMag(s,q,-x,y,radius,1000*tolerance)
    outer=area(rho)
    integral,error=(quad(lambda t:area(rho*math.sqrt(max(0,1-t*t))),0,1,
                         epsabs=norm*tolerance,epsrel=tolerance,limit=150) if c else (0.,0.))
    queue.put(dict(value=((1-c)*outer+c*integral)/norm,quadrature_error=c*error/norm,calls=calls))
def main():
    os.sched_setaffinity(0,{0});out=[]
    inputs=list(csv.DictReader((ROOT/'figures/recal2026/adaptive-vbm-six-panel-20261014/inputs.tsv').open(),delimiter='\t'))
    for inp in inputs:
        if inp['geom_id'] not in ['1361','1366','3486']:continue
        row=dict(id=inp['geom_id'],input=inp,method='independent_VBM_uniform_area_layer_cake',values=[])
        for tolerance in [1e-6,1e-7]:
            queue=mp.Queue();p=mp.Process(target=calculate,args=(inp,tolerance,queue));start=time.monotonic();p.start();p.join(30)
            if p.is_alive():p.terminate();p.join();value=dict(reason='timeout',valid=False)
            elif p.exitcode or queue.empty():value=dict(reason='reference_failed',valid=False)
            else:value=queue.get()
            queue.close();value.update(tolerance=tolerance,seconds=time.monotonic()-start);row['values'].append(value)
            print(inp['geom_id'],value,flush=True)
        if all('value' in v for v in row['values']):
            a,b=row['values'];row['relative_stability']=abs(a['value']/b['value']-1)
            row['valid']=row['relative_stability']<1e-5 and b['quadrature_error']<1e-5*abs(b['value'])
        else:row['valid']=False
        out.append(row);(OUT/'independent-layer-cake-scaled.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
