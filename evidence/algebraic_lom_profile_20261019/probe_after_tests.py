from pathlib import Path
import time,subprocess,os,json
import numpy as np
root=Path.cwd();e=root/'evidence/algebraic_lom_profile_20261019';os.sched_setaffinity(0,{0})
for _ in range(900):
 if (e/'finished.json').exists():break
 if 'Traceback' in (e/'finish.log').read_text():raise RuntimeError('validation failed')
 time.sleep(1)
else:raise RuntimeError('validation did not finish')
logs=[]
for i in range(3):
 r=subprocess.run([str(e/'profile-adaptive')],capture_output=True,text=True,check=True);logs.append(r.stdout);print(r.stdout,flush=True)
a=np.load(e/'sorted-public-values.npy');b=np.loadtxt(e/'driver-values.txt');d=np.abs(a-b)/np.abs(a)
result={'logs':logs,'max_value_relative':float(d.max()),'count_above_1e8':int(np.sum(d>1e-8))}
(e/'adaptive-probe.json').write_text(json.dumps(result,indent=2));print(result['max_value_relative'],flush=True)
