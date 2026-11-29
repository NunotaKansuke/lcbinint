from pathlib import Path
import subprocess,time,sys
r=Path.cwd();e=r/'evidence/algebraic_lom_profile_20261019'
for _ in range(900):
 if (e/'final-finished.json').exists():break
 if 'Traceback' in (e/'finish-final.log').read_text():raise RuntimeError('final verification failed')
 time.sleep(1)
else:raise RuntimeError('final verification timeout')
subprocess.run([sys.executable,'-B',str(e/'finalize.py')],check=True)
subprocess.run(['sha256sum','--check','--quiet','SHA256SUMS'],cwd=e,check=True)
subprocess.run(['git','diff','--check'],cwd=r,check=True)
print('REPORT AND CHECKSUMS VERIFIED',flush=True)
