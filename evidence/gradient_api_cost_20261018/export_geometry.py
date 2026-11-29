from pathlib import Path
import runpy
O=Path(__file__).resolve().parent
state=runpy.run_path(str(O/'profile.py'))
np=state['np'];geometry=state['curve']._native.finite_source_geometry(state['t'],**state['p'])
data=np.column_stack([geometry.separation,geometry.mass_ratio,geometry.source_x,geometry.source_y,geometry.source_radius,np.load(O/'value.npz')['magnifications']])
with (O/'geometry.txt').open('w') as handle:
 handle.write(str(len(data))+'\n');np.savetxt(handle,data,fmt='%.17g')
