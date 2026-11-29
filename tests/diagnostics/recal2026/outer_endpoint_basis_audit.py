"""Analytic audit of Eq15 endpoint moments, without any lens solves."""
import json, math
from pathlib import Path
import numpy as np


def weights(eta):
    return np.array([3/8+eta+.5*eta*eta,9/8-.5*eta*eta])


def moment(eta,p):
    length=eta+1.5
    return length**(p+1)/(p+1)-float(weights(eta)@np.array([eta**p,(eta+1)**p]))


def main():
    out=Path('tests/diagnostics/results/recal2026/outer-endpoint-basis-20261013-v1');out.mkdir(exist_ok=False)
    cases=[]
    for eta in (.01,.05,.15,.3,.5,.75,.99):
        assert abs(moment(eta,0))<2e-15
        assert abs(moment(eta,1))<2e-15
        for h in (1/16,1/64):
            # Unit circle width at inward distance t: 2 sqrt(2t-t^2).
            t=h*(eta+np.arange(3));values=2*np.sqrt(2*t-t*t)
            matrix=np.column_stack([np.sqrt(t[:2]),t[:2]**1.5])
            coefficients=np.linalg.solve(matrix,values[:2])
            predicted=float(coefficients@np.array([t[2]**.5,t[2]**1.5]))
            length=h*(eta+1.5)
            # Exact integral of the circle width on this panel.
            u=length-1
            exact=u*math.sqrt(max(0,1-u*u))+math.asin(u)+math.pi/2
            q=h*float(weights(eta)@values[:2])
            residual=sum(float(a)*h**(p+1)*moment(eta,p) for a,p in zip(coefficients,(.5,1.5)))
            cases.append(dict(eta=eta,h=h,exact=exact,quadrature=q,actual_residual=exact-q,model_residual=residual,remaining_after_model=exact-q-residual,third_sample_defect=values[2]-predicted))
    result=dict(scope='Known endpoint, analytic unit-circle panel only; no total microlensing error guarantee',moments=[dict(eta=e,constant=moment(e,0),linear=moment(e,1),sqrt=moment(e,.5)) for e in (.01,.15,.5,.99)],cases=cases,max_remaining_over_original=max(abs(r['remaining_after_model']/r['actual_residual']) for r in cases))
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(result['moments']);print('maximum remaining / original',result['max_remaining_over_original'])

if __name__=='__main__':main()
