"""Generate summaries and figures once the independent measurement finishes."""
import json,os,subprocess,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'tests/diagnostics/results/recal2026/final-adaptive-vbm-six-panel-20261013'
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MPLCONFIGDIR']=str(OUT/'matplotlib-cache')

def main():
 while True:
  statuses=[json.loads((OUT/name).read_text()) for name in ('status.json','scale-status.json')]
  if all(status['state']=='measurement_complete' for status in statuses):break
  for name,status in zip(('adaptive','scale'),statuses):
   if status['state']=='incomplete':raise RuntimeError(f'{name} measurement incomplete: inspect retained shard')
   if status['state']!='measurement_complete':
    try:os.kill(status['pid'],0)
    except (ProcessLookupError,KeyError):raise RuntimeError(f'{name} coordinator stopped before completion')
  time.sleep(15)
 result=subprocess.run([sys.executable,str(ROOT/'tests/diagnostics/recal2026/final_adaptive_paper_report.py')],cwd=ROOT)
 if result.returncode:raise RuntimeError('report generation failed')
 state=dict(state='artifacts_complete_visual_review_pending',expected_rows=14432,scale_rows=7216,completed_unix=time.time(),visual_review=False,certified=False,complete_error_model=False)
 (OUT/'finalization-status.json').write_text(json.dumps(state,indent=2)+'\n')
 print('All measurements, summary and four six-panel figures generated. Visual review still pending.',flush=True)

if __name__=='__main__':main()
