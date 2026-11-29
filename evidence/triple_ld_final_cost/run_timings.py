from pathlib import Path
import subprocess,sys,os
P=Path(__file__).resolve().parent;R=P.parent.parent;os.chdir(R)
for name in ['final-matrix','final-matrix-repeat']:
 with (P/(name+'.log')).open('w')as f:subprocess.run([sys.executable,str(P/'paired_matrix.py'),'final.so',name+'.json'],stdout=f,stderr=subprocess.STDOUT,check=True)
 print(name,'done',flush=True)
Q=R/'evidence/triple_speed_comparison_ld_20261028'
with (Q/'run.log').open('w')as f:subprocess.run([sys.executable,str(Q/'run.py')],stdout=f,stderr=subprocess.STDOUT,check=True)
print('VBM comparison done',flush=True)
