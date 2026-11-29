import os,sys
from pathlib import Path
root=Path(__file__).resolve().parents[2];here=Path(__file__).resolve().parent
os.environ['PYTHONDONTWRITEBYTECODE']='1';os.environ['XDG_CACHE_HOME']=str(here/'cache');os.environ['JAX_COMPILATION_CACHE_DIR']=str(here/'jax-cache');os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MPLCONFIGDIR']=str(here/'mpl')
sys.meta_path=[f for f in sys.meta_path if '_editable' not in type(f).__module__]
sys.path.insert(0,str(root/'build-point-selector'))
os.environ['LCBININT_PROBE_BUILD']=str(root/'build-point-selector')
os.environ['PYTHONPATH']=str(root/'build-point-selector')
import lcbinint
assert 'build-point-selector' in lcbinint.__file__,lcbinint.__file__
import lcbinint._lcbinint as native
print('TEST NATIVE:',native.__file__,flush=True)
import pytest
raise SystemExit(pytest.main(['-q','-p','no:cacheprovider','--basetemp',str(here/'pytest-tmp'),*(sys.argv[1:] or ['tests/regression','tests/jax_ir'])]))
