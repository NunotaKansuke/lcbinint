"""Retimed public Python APIs and VBM on the saved high-magnification inputs."""
import csv
import importlib.metadata
import json
import math
import os
from pathlib import Path
import statistics
import time
from polar_local_adaptive_check import load_native, ROOT, OUT
import VBMicrolensing


def main():
    native=load_native()
    rows=json.loads((OUT/'high-selected.json').read_text())
    output=[]
    for index,r in enumerate(rows):
        s,q,rho,x,y,c=map(float,(r[k] for k in ['s','q','rho','time','y','c']))
        reference=float(r['reference'])
        for target in [1e-3,1e-4]:
            vbm=VBMicrolensing.VBMicrolensing();vbm.a1=c;vbm.Tol=1e-12;vbm.RelTol=target
            ld=native.LimbDarkening(c,0)
            def polar():return native.binary_adaptive_polar_flux(x,y,s=s,q=1/q,rho=rho,limb_darkening=ld,relative_tolerance=target)
            def cart8():return native.binary_adaptive_flux(x,y,s=s,q=1/q,rho=rho,limb_darkening=ld,initial_bins=8,relative_tolerance=target)
            def cart16():return native.binary_adaptive_flux(x,y,s=s,q=1/q,rho=rho,limb_darkening=ld,initial_bins=16,relative_tolerance=target)
            def vbm_call():return (vbm.BinaryMagDark if c else vbm.BinaryMag)(s,q,-x,y,rho,1e-12)
            functions=dict(polar_adaptive=polar,cartesian8=cart8,cartesian16=cart16,vbm=vbm_call)
            times={k:[] for k in functions};results={};exceptions={}
            names=list(functions)
            for name in names:
                try:results[name]=functions[name]()
                except Exception as e:exceptions[name]=str(e)
            for repeat in range(3):
                shift=(index+repeat)%len(names)
                for name in names[shift:]+names[:shift]:
                    if name in exceptions:continue
                    begin=time.perf_counter()
                    try:results[name]=functions[name]()
                    except Exception as e:exceptions[name]=str(e);continue
                    times[name].append((time.perf_counter()-begin)*1000)
            for name in names:
                if name in exceptions:output.append(dict(sample_id=r['geom_id'],profile=r['profile'],target=target,method=name,exception=exceptions[name]));continue
                got=results[name]
                magnitude=got if name=='vbm' else got['magnification']
                error=abs(magnitude/reference-1)
                output.append(dict(sample_id=r['geom_id'],profile=r['profile'],target=target,method=name,magnification=magnitude,
                    relative_error=error,accurate=error<=target,met=None if name=='vbm' else got['estimated_target_met'],
                    ms=statistics.median(times[name]),result=None if name=='vbm' else got))
    result=dict(rows=output,native_path=native.__file__,vbm_version=importlib.metadata.version('VBMicrolensing'),
        timing='public Python calls; LC includes fresh LensModel, centre images, caustic/support preparation and adaptive kernel; VBM finite-source call, object creation excluded; warmup then rotated order and three-repeat median; CPU0, one thread')
    (OUT/'api-comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    print('public API calls',len(output),'exceptions',sum('exception' in r for r in output),
        'polar false accepts',sum(r['method']=='polar_adaptive' and r.get('met') and not r.get('accurate') for r in output))

if __name__=='__main__':main()
