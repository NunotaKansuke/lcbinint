"""Independent numerical integrals of the quadratic angular-contact model."""
import json,math,random
from scipy.integrate import quad
from polar_local_adaptive_check import ROOT
OUT=ROOT/'tests/diagnostics/results/recal2026/polar-geometry-rework'
def main():
    rng=random.Random(202610140507);rows=[]
    for i in range(32):
        A=10**rng.uniform(-5,1);B=10**rng.uniform(-3,3);radius=10**rng.uniform(-2,1);rho=10**rng.uniform(-4,-.5)
        u=min(rho*rho/A,B*radius*radius/A)*.001;width=math.sqrt(2*A*u/B)
        for c in [0.,.5,1.]:
            uniform=(1-c)*2*radius*math.sqrt(2*A/B)
            dark=c*math.pi*radius*A/(rho*math.sqrt(2*B))
            analytic=uniform*math.sqrt(u)+dark*u
            # Integrate r*I(r) over the actual quadratic-model radial interval,
            # with an independent sine substitution in its radial coordinate.
            value,error=quad(lambda t:(radius+width*math.sin(t))*(1-c+c*math.sqrt(A*u)*math.cos(t)/rho)
                *width*math.cos(t)/analytic,-math.pi/2,math.pi/2,epsabs=1e-12,epsrel=1e-12)
            difference=abs(value-1)
            rows.append(dict(id=i,c=c,A=A,B=B,radius=radius,rho=rho,u=u,relative_error=difference,passed=difference<1e-11))
    result=dict(conditions=len(rows),failures=sum(not r['passed'] for r in rows),maximum_relative_error=max(r['relative_error'] for r in rows),rows=rows)
    (OUT/'fold-model-audit.json').write_text(json.dumps(result,indent=2)+'\n');print({k:v for k,v in result.items() if k!='rows'})
    return int(result['failures']>0)
if __name__=='__main__':raise SystemExit(main())
