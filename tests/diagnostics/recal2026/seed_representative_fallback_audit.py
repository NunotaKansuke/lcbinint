"""Only the missing regular witness is rooted when the centre is ambiguous."""
import argparse, hashlib, json, os, time
from pathlib import Path
import mpmath as mp
import numpy as np
from .probe_build import activate
from .critical_cluster_and_contact_audit import roots_equal_mass, mapped

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    os.environ.update(LCBININT_REPRESENTATIVE_PROBES='critical-seeds',LCBININT_CAUSTIC_FACTOR='1',LCBININT_CRITICAL_SUPPORT_CERTIFICATE='1',LCBININT_POLAR_GEOMETRY_GRID='1',LCBININT_CARTESIAN_GEOMETRY_OUTER_GUARD='1',LCBININT_PROBE_STATS='1')
    lc=activate();native=lc._lcbinint;mp.mp.dps=80;rows=[]
    for z in roots_equal_mass(1.,mp.pi/3):
        centre=mapped(z,1.);x,y=float(centre.real),float(centre.imag)
        for grid in ('cartesian','polar'):
            curve=lc.LightCurve(lens='binary',options=lc.Options(coordinates='vbm',nbin=16,max_source_bins=16,inverse_ray_grid=grid,point_source_threshold=0.,hexadecapole_threshold=0.,adaptive_hex_threshold=0.))
            params=dict(t0=0.,tE=1.,u0=y,alpha=0.,s=1.,q=1.,rho=.04,limb_darkening_c=.5)
            native.reset_probe_counters();started=time.perf_counter();info=curve.info(np.array([x]),**params)
            rows.append(dict(x=x,grid=grid,params=params,seconds=time.perf_counter()-started,value=float(info.finite_source_magnifications[0]),converged=bool(info.finite_source_converged[0]),counters=dict(native.probe_counters())))
    result=dict(rows=rows,native_sha256=hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),scope='Centre exactly near a fold; fallback regular probe inside source disk; fixed nbin, no area error guarantee')
    (a.output/'audit.json').write_text(json.dumps(result,indent=2));print([(r['grid'],r['counters']['critical_centre_solves'],r['counters']['critical_support_proven']) for r in rows],flush=True)
    if not all(np.isfinite(r['value']) for r in rows):raise RuntimeError('nonfinite value')
    if not any(r['counters']['critical_centre_solves'] for r in rows):raise RuntimeError('fallback was not exercised')
    if any(r['counters']['critical_centre_solves']>1 for r in rows):raise RuntimeError('pilot required more than one new representative')

if __name__=='__main__':main()
