"""Independent sextic-slice reference shared by bounded boundary audits."""
import mpmath as mp
import numpy as np
from numpy.polynomial import Polynomial as P


def rectangle_area_reference(s,q,xlo,xhi,ylo,yhi):
    qr=min(q,1/q);m1=1/(1+qr);m2=qr*m1;a=-abs(s) if q<1 else abs(s)
    ms,mq=mp.mpf(s),mp.mpf(q);mqr=min(mq,1/mq);mm1=1/(1+mqr);mm2=mqr*mm1;ma=-abs(ms) if mq<1 else abs(ms)
    def g(x,y):
        z=mp.mpc(x,y);f=z-mm1/(mp.conj(z)-ma)-mm2/mp.conj(z)-ma*mm1-mp.mpc(mp.mpf(.1),mp.mpf(.04))
        return abs(f)**2-mp.mpf(.12)**2
    def intersections(fixed,lo,hi,vertical):
        # Clear rational lens denominators to a real sextic. Local scaled
        # coordinates avoid catastrophic coefficients in narrow rows.
        mid=lo+(hi-lo)/2;scale=(hi-lo)/2
        z=P([complex(fixed,mid),complex(0,scale)]) if vertical else P([complex(mid,fixed),complex(scale,0)])
        zb=P(z.coef.conjugate());d=(zb-a)*zb
        f=(z-complex(a*m1+.1,.04))*d-m1*zb-m2*(zb-a)
        poly=f*P(f.coef.conjugate())-.12**2*d*P(d.coef.conjugate())
        roots=np.polynomial.polynomial.polyroots(poly.coef.real)
        found=[]
        for t in roots:
            if abs(t.imag)>1e-7 or not -1.000001<t.real<1.000001:continue
            seed=mp.mpf(mid)+mp.mpf(scale)*mp.mpf(float(t.real))
            fun=(lambda v:g(mp.mpf(fixed),v)) if vertical else (lambda v:g(v,mp.mpf(fixed)))
            root=mp.findroot(fun,(seed,seed+mp.mpf(scale)*mp.mpf('1e-7')),tol=mp.mpf('1e-52'),maxsteps=40)
            assert abs(fun(root))<mp.mpf('1e-45')
            if mp.mpf(lo)<root<mp.mpf(hi) and all(abs(root-v)>mp.mpf('1e-35') for v in found):found.append(root)
        return sorted(found)
    cuts=sorted(set([mp.mpf(xlo),mp.mpf(xhi)]+intersections(ylo,xlo,xhi,False)+intersections(yhi,xlo,xhi,False)))
    def height(x):
        ys=[mp.mpf(ylo)]+intersections(float(x),ylo,yhi,True)+[mp.mpf(yhi)]
        # The x fed to the independent root solver is exact binary64.
        return sum((v-u) for u,v in zip(ys,ys[1:]) if g(mp.mpf(float(x)),(u+v)/2)<0)
    refs=[]
    for order in (16,32,64):
        nodes,weights=np.polynomial.legendre.leggauss(order);area=mp.mpf(0)
        for lo,hi in zip(cuts,cuts[1:]):
            mid=(lo+hi)/2;half=(hi-lo)/2
            area+=half*sum(mp.mpf(float(w))*height(mid+half*mp.mpf(float(x))) for x,w in zip(nodes,weights))
        refs.append(area)
    uncertainty=max(abs(refs[2]-refs[1]),abs(refs[1]-refs[0]))
    return refs,uncertainty
