from pathlib import Path
import sys,os,hashlib
E=Path(__file__).resolve().parent;S=E/'source';B=Path(os.environ.get('REVIEW_PACKAGE',str(E/'build')))
os.environ.update(PYTHONDONTWRITEBYTECODE='1',XDG_CACHE_HOME=str(E/'cache'),JAX_COMPILATION_CACHE_DIR=str(E/'jax-cache'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLCONFIGDIR=str(E/'mpl'),TMPDIR=str(E),LCBININT_PROBE_BUILD=str(B),PYTHONPATH=str(B))
os.sched_setaffinity(0,{int(os.environ.get('REVIEW_CPU','0'))});sys.meta_path=[f for f in sys.meta_path if '_editable' not in type(f).__module__];sys.path.insert(0,str(B))
import lcbinint
import lcbinint._lcbinint as native
assert Path(native.__file__).is_relative_to(B),native.__file__
print('NATIVE',native.__file__,hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),flush=True)
import pytest
os.chdir(S)
raise SystemExit(pytest.main(['-q','-p','no:cacheprovider','--basetemp',str(E/('pytest-'+sys.argv[1])),*sys.argv[2:]]))
