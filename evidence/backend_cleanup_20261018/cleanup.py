from pathlib import Path
import re, json
R=Path(__file__).resolve().parents[2]
old=R/'src/lcbinint/magnification/holonomic'
new=R/'src/lcbinint/magnification/algebraic_boundary'
api=R/'build-route-unified/fused-gradient/api-include'
source=R/'src'

def closure(entries, roots, allowed):
    seen=set(); todo=list(entries)
    while todo:
        p=todo.pop().resolve()
        if p in seen: continue
        seen.add(p)
        for inc in re.findall(r'^\s*#\s*include\s*"([^"]+)"',p.read_text(),re.M):
            candidates=[p.parent/inc]+[root/inc for root in roots]
            q=next((c.resolve() for c in candidates if c.is_file()),None)
            if q and any(q.is_relative_to(a) for a in allowed): todo.append(q)
    return seen
base=closure([old/x for x in ['seeded_radial_frontier_value.hpp','source_disk_gradient.hpp','fused_gradient.hpp']], [source], [old])
tangent=closure([api/'lcbinint/magnification/holonomic/seeded_radial_frontier.hpp'],[api,source],[api])

def rename_text(s, private=False):
    if private:
        s=s.replace('lcbinint::holonomic_fused','lcbinint::algebraic_boundary::tangent')
        s=s.replace('lcbinint/magnification/holonomic/','lcbinint/magnification/algebraic_boundary/tangent/')
    s=s.replace('holonomic_transport','angular_transport').replace('holonomic_ode_transport','angular_ode_transport')
    s=s.replace('lcbinint::holonomic','lcbinint::algebraic_boundary')
    s=s.replace('lcbinint/magnification/holonomic/','lcbinint/magnification/algebraic_boundary/')
    s=s.replace('kHolo','kAngular').replace('holo_','boundary_').replace('HOLO','BOUNDARY')
    s=s.replace('holonomic','algebraic-boundary').replace('Holonomic','Algebraic-boundary')
    return s

def filename(n): return n.replace('holonomic_transport','angular_transport').replace('holonomic_ode_transport','angular_ode_transport')
for p in base:
    dest=new/filename(str(p.relative_to(old))); dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(rename_text(p.read_text()))
for p in tangent:
    # Flatten the old include root and its kernel directory into one private tree.
    rel=p.relative_to(api)
    if str(rel).startswith('lcbinint/magnification/holonomic/'):
        rel=p.relative_to(api/'lcbinint/magnification/holonomic')
    dest=new/'tangent'/filename(str(rel)); dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(rename_text(p.read_text(),True))
s=rename_text((old/'fused_gradient.cpp').read_text())
s=s.replace('"lcbinint/magnification/algebraic_boundary/seeded_radial_frontier.hpp"','"tangent/seeded_radial_frontier.hpp"')
s=s.replace('lcbinint::algebraic-boundary_fused','lcbinint::algebraic_boundary::tangent')
(new/'fused_gradient.cpp').write_text(s)
(R/'evidence/backend_cleanup_20261018/header_adoption.json').write_text(json.dumps({'value_headers': sorted(str(p.relative_to(R)) for p in base),'tangent_headers':sorted(str(p.relative_to(R)) for p in tangent)},indent=2)+'\n')
print('adopted',len(base),'value headers and',len(tangent),'tangent headers')
