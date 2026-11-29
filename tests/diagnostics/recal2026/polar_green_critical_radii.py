"""Independent critical-curve distance extrema for layer-cake breakpoints."""
import math


def critical_contact_angles(inp, radius, extremum, all_extrema=()):
    import mpmath as m
    m.mp.dps=50
    a,q=m.mpf(float(inp['s'])),m.mpf(float(inp['q']))
    m1,m2=1/(1+q),q/(1+q)
    center=m.mpc(float(inp['time']),abs(float(inp['y'])))
    radius=m.mpf(float(radius))
    seed=m.mpc(extremum['x'],extremum['y'])
    phase0=m.arg(m1/(seed-a)**2+m2/seed**2)
    continuation={phase0:seed}
    def mapped_at(phi):
        anchor=min(continuation,key=lambda p:abs(phi-p))
        z=continuation[anchor]
        steps=max(1,int(m.ceil(abs(phi-anchor)/m.mpf('.05'))))
        for step in range(1,steps+1):
            phase=m.exp(1j*(anchor+(phi-anchor)*step/steps))
            for _ in range(50):
                g=m1/(z-a)**2+m2/z**2
                if abs(g-phase)<m.mpf('1e-40'):
                    break
                z-=(g-phase)/(-2*m1/(z-a)**3-2*m2/z**3)
            else:
                raise RuntimeError('critical contact continuation failed')
        continuation[phi]=z
        return z-m1/(m.conj(z)-a)-m2/m.conj(z)-a*m1
    if abs(mapped_at(phase0)-center)>=radius:
        return []
    result=[]
    for direction in (-1,1):
        lo=m.mpf(0)
        probes={m.mpf('.05')*j for j in range(1,253)}
        for item in all_extrema:
            if m.mpf(item['wide_radius'])<radius:continue
            other=m.mpc(item['x'],item['y'])
            phase=m.arg(m1/(other-a)**2+m2/other**2)
            for winding in range(-2,3):
                distance=direction*(phase+2*m.pi*winding-phase0)
                if 0<distance<=4*m.pi:probes.add(distance)
        found=False
        for hi in sorted(probes):
            if abs(mapped_at(phase0+direction*hi)-center)>=radius:
                found=True;break
            lo=hi
        if not found:
            continue
        for _ in range(130):
            mid=(lo+hi)/2
            if abs(mapped_at(phase0+direction*mid)-center)<radius:lo=mid
            else:hi=mid
        delta=mapped_at(phase0+direction*(lo+hi)/2)-center
        if abs(abs(delta)-radius)>m.mpf('1e-30'):
            raise RuntimeError('critical contact distance residual')
        result.append(str(m.arg(delta)%(2*m.pi)))
    return sorted(result,key=m.mpf)


def critical_radii(inp, angles=64):
    import mpmath as m
    import numpy as np
    m.mp.dps = 50
    a, q = m.mpf(float(inp['s'])), m.mpf(float(inp['q']))
    m1, m2 = 1/(1+q), q/(1+q)
    center = m.mpc(float(inp['time']), abs(float(inp['y'])))
    rho = m.mpf(float(inp['rho']))

    def values(z):
        g = m1/(z-a)**2+m2/z**2
        gp = -2*m1/(z-a)**3-2*m2/z**3
        source = z-m1/(m.conj(z)-a)-m2/m.conj(z)-a*m1
        delta = source-center
        dx = 2*m.re(m.conj(delta)*(1+m.conj(g)))
        dy = 2*m.re(m.conj(delta)*1j*(1-m.conj(g)))
        hx, hy = -2*m.re(gp*m.conj(g)), 2*m.im(gp*m.conj(g))
        return 1-abs(g)**2, (dx*hy-dy*hx), abs(delta)

    candidates, rejected, rejection_reasons = [], 0, {}
    for index in range(angles):
        unit = m.exp(2j*m.pi*index/angles)
        coeff = [-unit, 2*unit*a, 1-unit*a*a, -2*m2*a, m2*a*a]
        proposals = np.roots([complex(v) for v in coeff])
        roots = []
        for initial in proposals:
            z = m.mpc(initial)
            for _ in range(40):
                f = m1/(z-a)**2+m2/z**2-unit
                if abs(f)<m.mpf('1e-40'):
                    break
                z -= f/(-2*m1/(z-a)**3-2*m2/z**3)
            else:
                raise RuntimeError('critical quartic proposal failed')
            if all(abs(z-old)>m.mpf('1e-30') for old in roots):
                roots.append(z)
        if len(roots)!=4:
            raise RuntimeError('critical quartic incomplete')
        for z in roots:
            if values(z)[2]>3*rho:
                continue
            def point_at(phi):
                phase=m.exp(1j*phi)
                point=z
                for _ in range(50):
                    g=m1/(point-a)**2+m2/point**2
                    if abs(g-phase)<m.mpf('1e-40'):
                        return point
                    point-=(g-phase)/(-2*m1/(point-a)**3-2*m2/point**3)
                raise RuntimeError('critical continuation failed')
            def stationary_at(phi):
                point=point_at(phi)
                phase=m.exp(1j*phi)
                g=m1/(point-a)**2+m2/point**2
                gp=-2*m1/(point-a)**3-2*m2/point**3
                dz=1j*phase/gp
                mapped=point-m1/(m.conj(point)-a)-m2/m.conj(point)-a*m1
                derivative=dz+m.conj(g)*m.conj(dz)
                stationary=2*m.re(m.conj(mapped-center)*derivative)/rho**2
                return stationary
            try:
                initial=2*m.pi*index/angles
                phi=m.findroot(stationary_at,(initial-m.mpf('.02'),initial+m.mpf('.02')),
                               tol=m.mpf('1e-35'),maxsteps=60)
                point=point_at(phi)
                x,y=m.re(point),m.im(point)
                det, stationary, radius = values(point)
                if abs(det)>m.mpf('1e-30') or abs(stationary/rho)>m.mpf('1e-30'):
                    raise RuntimeError('critical distance residual')
                if 0<radius<rho and all(abs(radius-r['wide_radius'])>rho*m.mpf('1e-20')
                                      for r in candidates):
                    candidates.append(dict(wide_radius=radius, radius=float(radius),
                        x=str(x), y=str(y), determinant_residual=float(abs(det)),
                        stationarity_residual=float(abs(stationary/rho))))
            except (ValueError, ZeroDivisionError, RuntimeError) as exc:
                rejected += 1
                reason=str(exc)[:160]
                rejection_reasons[reason]=rejection_reasons.get(reason,0)+1
    candidates.sort(key=lambda r:r['radius'])
    for row in candidates:
        row['wide_radius'] = str(row['wide_radius'])
    return dict(extrema=candidates, rejected_seeds=rejected,
                sampling_angles=angles, precision_digits=50,rejection_reasons=rejection_reasons,
                note='verified extrema used as split points; not a completeness proof')
