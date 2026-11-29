"""Bounded local endpoint experiment; no production correction or guarantee."""
import json,math,hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares,root
from scipy.integrate import quad
from numpy.polynomial import Polynomial as P

INPUT=Path('tests/diagnostics/results/recal2026/cartesian-residual-diagnostic-20261013-v2/traces.json')
OUT=Path('tests/diagnostics/results/recal2026/lens-endpoint-model-20261013-v2')

def chains(events):
    rows={}
    for i,e in enumerate(events):rows.setdefault(e['iy'],[]).append(i)
    before=[[] for e in events];after=[[] for e in events]
    for i,e in enumerate(events):
        for j in rows.get(e['iy']+1,[]):
            f=events[j]
            if e['lo']<=f['hi']+1 and f['lo']<=e['hi']+1:after[i].append(j);before[j].append(i)
    for i in range(len(events)):
        for direction,links,opposite in ((1,after,before),(-1,before,after)):
            if opposite[i]:continue
            seq=[i]
            while len(seq)<4 and len(links[seq[-1]])==1:
                j=links[seq[-1]][0]
                if len(opposite[j])!=1:break
                seq.append(j)
            if len(seq)==4:yield direction,[events[j] for j in seq]

GAUSS_X,GAUSS_W=np.polynomial.legendre.leggauss(16)

def fast_model(width,h,weights):
    v=width**2;coef=np.array([v[0],v[1]-v[0]-.5*(v[2]-2*v[1]+v[0]),.5*(v[2]-2*v[1]+v[0])])
    roots=np.polynomial.polynomial.polyroots(coef)
    eligible=[-float(z.real) for z in roots if abs(z.imag)<1e-9 and -1.5<z.real<0]
    if not eligible:return None
    eta=min(eligible);length=eta+1.5
    # Shift polynomial to its estimated zero, then t=u^2 removes the
    # square-root singularity; 16 fixed Gaussian nodes, no lens-map queries.
    linear=coef[1]-2*eta*coef[2];quadratic=coef[2]
    if linear<=0 or linear+quadratic*length<=0:return None
    end=math.sqrt(length);u=.5*end*(GAUSS_X+1)
    integral=h*.5*end*float(GAUSS_W@(2*u*u*np.sqrt(linear+quadratic*u*u)))
    estimated=integral-h*float(np.array(weights)@width[:2])
    prediction=np.polynomial.polynomial.polyval(3,coef)
    defect=abs(math.sqrt(max(prediction,0))-width[3])/max(width)
    return dict(eta=float(eta),residual=float(estimated),fourth_defect=float(defect))

def evaluate(r, direction,es,high_precision=False):
    h=es[0]['cell_spacing'];width=np.array([e['midpoint_area']/h for e in es])
    # Uniform-source only: row flux / h is the geometric width.
    initial=width[0]**2/max(width[1]**2-width[0]**2,1e-30)
    def basis(eta):
        t=eta+np.arange(3);return np.column_stack([np.sqrt(t),t**1.5])
    scale=max(width)
    def fun(v):return (basis(v[0])@v[1:]-width[:3])/scale
    fit=least_squares(fun,[min(max(initial,.001),.999),width[1],0.],bounds=([1e-6,0,-np.inf],[1.5,np.inf,np.inf]),xtol=1e-12,ftol=1e-12,gtol=1e-12,max_nfev=80)
    eta,a,b=fit.x
    predicted=a*math.sqrt(eta+3)+b*(eta+3)**1.5
    mismatch=abs(predicted-width[3])/scale
    fast=fast_model(width,h,[e['outer_weight'] for e in es[:2]])
    q=1/r['q'];m1=1/(1+r['q']);m2=r['q']*m1;s=r['s'];zs=complex(r['x'],r['y']);rho=r['rho']
    def g(x,y):
        z=complex(x,y);f=z-m1/(z.conjugate()-s)-m2/z.conjugate()-s*m1-zs
        return abs(f)**2-rho*rho
    def equations(v):
        x,y=v;z=complex(x,y);f=z-m1/(z.conjugate()-s)-m2/z.conjugate()-s*m1-zs;k=m1/(z-s)**2+m2/z**2
        return [g(x,y),2*(f.conjugate()*(1+k.conjugate())).real]
    x0=h*(es[0]['lo']+es[0]['hi'])/2;y0=h*es[0]['iy'];guess=[x0,y0-direction*eta*h]
    sol=root(equations,guess,tol=1e-10)
    xend,yend=sol.x
    if high_precision:
        import mpmath as mp
        mp.mp.dps=60
        sm=mp.mpf(s);qm=mp.mpf(r['q']);m1m=1/(1+qm);m2m=qm*m1m;source=mp.mpc(r['x'],r['y']);rm=mp.mpf(rho)
        def gm(x,y):
            z=mp.mpc(x,y);f=z-m1m/(mp.conj(z)-sm)-m2m/mp.conj(z)-sm*m1m-source
            return abs(f)**2-rm**2
        def dxm(x,y):
            z=mp.mpc(x,y);f=z-m1m/(mp.conj(z)-sm)-m2m/mp.conj(z)-sm*m1m-source;k=m1m/(z-sm)**2+m2m/z**2
            return 2*mp.re(mp.conj(f)*(1+mp.conj(k)))
        endpoint=mp.findroot((gm,dxm),(mp.mpf(xend),mp.mpf(yend)),tol=mp.mpf('1e-48'),maxsteps=40)
        xend,yend=map(float,endpoint)
    true_eta=direction*(y0-yend)/h
    if not sol.success or np.linalg.norm(equations(sol.x))>1e-8*rho*rho or not 0<true_eta<1.5:raise ValueError('unresolved local turn')
    xlo=h*(min(e['lo'] for e in es)-3);xhi=h*(max(e['hi'] for e in es)+3)
    def slice_width(t):
        y=yend+direction*t*h;mid=(xlo+xhi)/2;half=(xhi-xlo)/2
        z=P([complex(mid,y),half]);zb=P(z.coef.conjugate());d=(zb-s)*zb
        f=(z-complex(s*m1+r['x'],r['y']))*d-m1*zb-m2*(zb-s)
        poly=(f*P(f.coef.conjugate())-rho*rho*d*P(d.coef.conjugate())).coef.real
        rr=np.polynomial.polynomial.polyroots(poly);xs=sorted(mid+half*v.real for v in rr if abs(v.imag)<1e-7 and -1<v.real<1)
        if len(xs)!=2:raise ValueError('slice not a unique interval')
        if high_precision:
            refined=[mp.findroot(lambda x:gm(x,mp.mpf(y)),(mp.mpf(x),mp.mpf(x)+mp.mpf(h)*mp.mpf('1e-6')),tol=mp.mpf('1e-48'),maxsteps=40) for x in xs]
            return float(refined[1]-refined[0])
        return xs[1]-xs[0]
    # Substitute t=u^2 to regularize the turn singularity.
    length=true_eta+1.5
    exact,uncertainty=quad(lambda u:2*u*h*slice_width(u*u),0,math.sqrt(length),epsabs=max(rho*rho*1e-12,1e-20),epsrel=1e-8,limit=60)
    used=h*sum(e['midpoint_area']/h*e['outer_weight'] for e in es[:2])
    model_integral=h*((2/3)*a*(eta+1.5)**1.5+(2/5)*b*(eta+1.5)**2.5)
    model_quadrature=h*sum(e['outer_weight']*(a*math.sqrt(eta+j)+b*(eta+j)**1.5) for j,e in enumerate(es[:2]))
    estimated=model_integral-model_quadrature
    return dict(fast_model=fast,eta_estimated=float(eta),eta_reference=float(true_eta),eta_error=float(eta-true_eta),third_fit_defect=float(np.linalg.norm(fun(fit.x))),fourth_sample_relative_defect=float(mismatch),actual_panel_residual=float(exact-used),estimated_panel_residual=float(estimated),remaining=float(exact-used-estimated),reference_uncertainty=float(uncertainty),outer_weights=[e['outer_weight'] for e in es[:2]])

def main():
    OUT.mkdir(exist_ok=False);rows=[]
    for item in json.loads(INPUT.read_text()):
        r=item['input']
        if r['c']!=0:continue
        for direction,es in list(chains(item['events'])):
            record=dict(input=r,direction=direction,endpoint_row=es[0]['iy'])
            try:record.update(status='resolved',**evaluate(r,direction,es))
            except (ValueError,ZeroDivisionError,np.linalg.LinAlgError) as exc:record.update(status='unresolved',reason=str(exc))
            rows.append(record)
    valid=[r for r in rows if r['status']=='resolved'];qualified=[r for r in valid if abs(r['actual_panel_residual'])>10*r['reference_uncertainty']]
    ratios=[abs(r['remaining']/r['actual_panel_residual']) for r in qualified]
    fast_rows=[r for r in qualified if r['fast_model'] is not None]
    fast_ratios=[abs((r['actual_panel_residual']-r['fast_model']['residual'])/r['actual_panel_residual']) for r in fast_rows]
    totals=[]
    for item in json.loads(INPUT.read_text()):
        r=item['input']
        if r['c']!=0:continue
        group=[e for e in rows if e['input']['key']==r['key']]
        flux=math.pi*r['rho']**2
        for cutoff in (None,.01,.001):
            accepted=[e for e in group if e['status']=='resolved' and e['fast_model'] is not None and (cutoff is None or e['fast_model']['fourth_defect']<=cutoff)]
            corrected=r['magnification']+sum(e['fast_model']['residual'] for e in accepted)/flux
            totals.append(dict(key=r['key'],cutoff=cutoff,accepted=len(accepted),original_error=r['absolute_error'],corrected_error=abs(corrected-r['reference']),corrected_value=corrected))
    summary=dict(totals=totals,fast_eligible=len(fast_rows),fast_improved=sum(v<1 for v in fast_ratios),fast_median_ratio=float(np.median(fast_ratios)),fast_worst_ratio=max(fast_ratios),rows=rows,attempted=len(rows),resolved=len(valid),reference_qualified=len(qualified),improved=sum(v<1 for v in ratios),median_remaining_ratio=float(np.median(ratios)) if ratios else None,worst_remaining_ratio=max(ratios) if ratios else None,input_sha256=hashlib.sha256(INPUT.read_bytes()).hexdigest(),scope='Local uniform-source panels only; estimated endpoint, numeric sextic slice reference, no complete coverage or error bound; no runtime changes')
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print({k:v for k,v in summary.items() if k not in ('rows','totals')})

if __name__=='__main__':main()
