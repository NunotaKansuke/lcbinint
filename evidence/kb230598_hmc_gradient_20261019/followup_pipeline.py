from pathlib import Path
import json,os,sys,time,subprocess
p=Path(__file__).resolve().parent;parent=int(json.loads(p.joinpath('timing_matrix-launch.json').read_text())['pid'])
while True:
 try:
  state=Path('/proc/'+str(parent)+'/stat').read_text().split()[2]
  if state=='Z':break
 except FileNotFoundError:break
 time.sleep(2)
files=[p/(a+'_'+b+'_timing.json') for a in ['lcbinint','autodiff_vbm','microjax','microlux'] for b in ['uniform','paper_ld']];assert all(x.exists() for x in files),'incomplete timing matrix'
for stage in ['vbm_timing','strict_gradient','full_fd']:
 log=open(p/(stage+'-launcher.log'),'ab');c=subprocess.Popen([sys.executable,str(p/'run_stage.py'),stage],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);p.joinpath('followup-progress.json').write_text(json.dumps({'stage':stage,'coordinator_pid':c.pid,'updated_unix':time.time()})+'\n');c.wait()
p.joinpath('followup-complete.json').write_text(json.dumps({'complete':True,'finished_unix':time.time()})+'\n')
