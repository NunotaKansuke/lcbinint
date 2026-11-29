"""State-independent nested uniform-area references, with bounded workers."""
import csv,json,math,multiprocessing as mp,os,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'tests/diagnostics/results/recal2026/polar-geometry-rework'
def calculate(inp,queue):
    import VBMicrolensing
    import numpy as np
    s,q,rho,x,y,c=[float(inp[k]) for k in ('s','q','rho','time','y','c')]
    norm=math.pi*rho*rho*(1-c/3)
    def area(radius):
        if radius==0:return 0.
        v=VBMicrolensing.VBMicrolensing();v.a1=0;v.Tol=1e-8;v.RelTol=1e-8
        return math.pi*radius*radius*v.BinaryMag(s,q,-x,y,radius,1e-8)
    outer=area(rho);values=[]
    for order in [16,32,64]:
        nodes,weights=np.polynomial.legendre.leggauss(order);integral=0
        for lo,hi in zip([0.,math.pi/8,math.pi/4,3*math.pi/8],[math.pi/8,math.pi/4,3*math.pi/8,math.pi/2]):
            midpoint=(lo+hi)/2;half=(hi-lo)/2
            integral+=half*sum(w*area(rho*math.cos(midpoint+half*t))*math.cos(midpoint+half*t) for t,w in zip(nodes,weights))
        values.append(dict(order=order,value=((1-c)*outer+c*integral)/norm))
    queue.put(dict(values=values,outer_magnification=outer/(math.pi*rho*rho)))
def main():
    os.sched_setaffinity(0,{0});out=[]
    for inp in csv.DictReader((ROOT/'figures/recal2026/adaptive-vbm-six-panel-20261014/inputs.tsv').open(),delimiter='\t'):
        if inp['geom_id'] not in ['1366','3486']:continue
        queue=mp.Queue();p=mp.Process(target=calculate,args=(inp,queue));start=time.monotonic();p.start();p.join(30)
        if p.is_alive():p.terminate();p.join();value=dict(valid=False,reason='timeout')
        elif p.exitcode or queue.empty():value=dict(valid=False,reason='reference_failed')
        else:
            value=queue.get();a,b,d=[r['value'] for r in value['values']]
            value['relative_stability']=max(abs(a/d-1),abs(b/d-1));value['valid']=bool(value['relative_stability']<1e-5)
        queue.close();value.update(id=inp['geom_id'],input=inp,seconds=time.monotonic()-start)
        out.append(value);print(inp['geom_id'],value,flush=True)
        (OUT/'independent-layer-cake-gauss-theta.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
