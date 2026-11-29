import sys
from pathlib import Path
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'evidence/kb230598_no_lom_api_20261018'))
from common import *
c=b.AutodiffVBM();c.SetObjectCoordinates(info['sky']['coordinates'])
@jax.jit
def geo(t):
 _,x,y=c.BinaryLightCurveParallax(jnp.asarray(vector),t,a1=None)
 return x,y
out=Path(__file__).resolve().parent
for name,ld in [('MOA_R',.614175),('KMTA02_I',.5281),('KMTC02_V',.70025),('KMTS42_I',.5281)]:
 x,y=geo(jnp.asarray(np.load(info['epochs_path'])[name]))
 np.savetxt(out/(name+'_routes.txt'),np.column_stack((np.asarray(x),np.asarray(y))),header=f'{separation:.17g} {q:.17g} {rho:.17g} {ld:.17g}',comments='')
