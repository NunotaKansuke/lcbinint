import subprocess,hashlib,json,os,sys
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent.parent
cmd=(R/'build-triple-native/CMakeFiles/lcbinint_python.dir/link.txt').read_text().replace('-flto=auto','-flto=2').replace('-o _lcbinint.cpython-310-x86_64-linux-gnu.so','-o '+str(P/'final-unstripped.so'))
(P/'final-relink-command.txt').write_text(cmd)
with (P/'final-relink.log').open('w')as log:subprocess.run(cmd,shell=True,cwd=R/'build-triple-native',check=True,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,TMPDIR=str(P/'compiler-tmp')))
identity={}
for label,f in [('production',R/'build-triple-native/lcbinint/_lcbinint.cpython-310-x86_64-linux-gnu.so'),('symbols',P/'final-unstripped.so')]:
 identity[label]=dict(sections=subprocess.check_output(['readelf','-SW',str(f)],text=True))
 for section in ['.text','.rodata','.eh_frame']:
  out=P/('final-'+label+section+'.bin');subprocess.run(['objcopy','--dump-section',section+'='+str(out),str(f)],check=True);identity[label][section]=hashlib.sha256(out.read_bytes()).hexdigest()
for section in ['.text','.rodata','.eh_frame']:assert identity['production'][section]==identity['symbols'][section],section
(P/'final-symbol-identity.json').write_text(json.dumps(identity,indent=2));print('exact native section identities verified',flush=True)
for script in ['profiles_final.py','symbolize_final.py','profile_summary_final.py']:
 subprocess.run([sys.executable,str(P/script)],check=True)
