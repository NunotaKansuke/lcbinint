"""Bounded exact-algebra exploration of Asada+2002 Eq. (2.23).

Invoke with an external timeout; this is not a runtime lens evaluator.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
from sympy.polys.rings import ring
from sympy import QQ


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--strip-known-factors",action="store_true")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter()
    domain,l,nu,x,y=ring("l,nu,x,y",QQ)
    x2,y2,l2=x*x,y*y,l*l
    r2=x2+y2; l3=l2*l; l4=l2*l2
    descending=[
        nu*l*y2*y,
        y2*(1+2*l*x-l2*(2-r2)-2*l3*x+l4-nu*(5*l*x-4*l2)),
        y*(-2*x-4*l*(x2-y2)+l2*(4*x-2*r2*x)+4*l3*x2-2*l4*x
           +nu*(l*(2+8*x2-2*y2)-10*l2*x+2*l3)),
        r2+l*(2*x2*x-10*x*y2)+l2*(-2*x2+2*y2+r2*r2)-2*l3*x*r2+l4*r2
           +nu*(l*(-2*x-4*x2*x+6*x*y2)+6*l2*x2-2*l3*x)+nu*nu*l2,
        y*(-2*x+8*l*x2-l2*(4*x+2*r2*x)+4*l3*x2-2*l4*x
           +nu*(l*(2-4*x2+y2)-2*l2*x+2*l3)),
        x2-2*l*x2*x+l2*(2*x2+r2*x2)-2*l3*x2*x+l4*x2
           +nu*(-l*(2*x+x*y2)+2*l2*x2-2*l3*x)+nu*nu*l2,
    ]
    p=list(reversed(descending)); derivative=[(i+1)*p[i+1] for i in range(5)]+[domain.zero]
    b=[[domain.zero for _ in range(5)] for _ in range(5)]
    for i in range(1,6):
        for j in range(i):
            term=p[i]*derivative[j]-p[j]*derivative[i]
            for k in range(i-j): b[i-1-k][j+k]+=term
    removed=domain.one
    if args.strip_known_factors:
        leading=p[5]
        for j in range(5): b[4][j]=b[4][j].exquo(leading)
        for i in range(5): b[i][4]=b[i][4].exquo(leading)
        removed*=leading*leading
        for index,monomial in ((2,y),(3,y*y)):
            for j in range(5): b[index][j]=b[index][j].exquo(monomial)
            for i in range(5): b[i][index]=b[i][index].exquo(monomial)
            removed*=monomial*monomial
        order=[4,0,1,2,3]
        b=[[b[i][j] for j in order] for i in order]
    previous=domain.one
    for k in range(4):
        pivot=b[k][k]
        if not pivot: raise RuntimeError("symbolic zero pivot")
        for i in range(k+1,5):
            for j in range(k+1,5):
                b[i][j]=(pivot*b[i][j]-b[i][k]*b[k][j]).exquo(previous)
        previous=pivot
        print(json.dumps(dict(pivot=k,terms=len(b[4][4]),seconds=time.perf_counter()-started)),flush=True)
    w=l2*r2*r2-4*x*l3*r2-r2*(1-l4-2*l2*nu)+4*x2*l4+2*x*l*(1-l4-2*l2*nu)-l2*nu*(2-2*l2-nu)
    factor=-4*l4*nu**4*y**12*w*w
    reduced_factor=factor.exquo(removed)
    caustic=b[4][4].exquo(reduced_factor)
    # Exact division and reconstruction, not a numerical fit.
    if reduced_factor*caustic!=b[4][4]: raise RuntimeError("factor reconstruction failed")
    terms=[dict(powers=list(powers),numerator=int(coeff.numerator),denominator=int(coeff.denominator))
           for powers,coeff in caustic.terms()]
    result=dict(status="EXACT_FACTOR_IDENTITY",seconds=time.perf_counter()-started,
                variables=["l","nu","x","y"],terms=terms)
    (args.output/"caustic-factor.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(status=result["status"],terms=len(terms),seconds=result["seconds"])),flush=True)


if __name__=="__main__": main()
