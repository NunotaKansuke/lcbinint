"""Measure warmed nbin16 relative-target scaling overhead, one worker."""
import csv,json,os,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'tests/diagnostics/results/recal2026/final-adaptive-vbm-six-panel-20261013'
def main():
 os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
 lines=(OUT/'scale-input.tsv').read_text().splitlines();shards=OUT/'scale-shards';shards.mkdir(exist_ok=True);start=time.time();done=0
 for idx,offset in enumerate(range(0,len(lines),32)):
  part=lines[offset:offset+32];inp=shards/f'{idx:04d}-input.tsv';raw=shards/f'{idx:04d}-raw.tsv';log=shards/f'{idx:04d}.log';inp.write_text('\n'.join(part)+'\n')
  def valid():
   if not raw.exists():return False
   r=list(csv.DictReader(raw.open(),delimiter='\t'));return len(r)==len(part) and [int(x['scale_key']) for x in r]==[int(x.split()[0]) for x in part]
  if not valid():
   if raw.exists():raw.rename(raw.with_suffix(f'.incomplete-{int(time.time())}.tsv'))
   with log.open('a') as f:
    proc=subprocess.Popen([str(OUT/'scale-runner'),str(inp),str(raw)],cwd=ROOT,stdout=f,stderr=f)
    (OUT/'scale-status.json').write_text(json.dumps(dict(state='running',pid=os.getpid(),worker_pid=proc.pid,completed=done,total=len(lines),shard=idx,elapsed_seconds=time.time()-start,updated_unix=time.time()),indent=2)+'\n')
    try:code=proc.wait(timeout=32*30)
    except subprocess.TimeoutExpired:proc.kill();proc.wait();code=-9
   if code or not valid():
    (OUT/'scale-status.json').write_text(json.dumps(dict(state='incomplete',shard=idx,exit_code=code,completed=done,total=len(lines)),indent=2)+'\n');raise RuntimeError(f'incomplete scale shard {idx}')
  done+=len(part);(OUT/'scale-status.json').write_text(json.dumps(dict(state='running',pid=os.getpid(),completed=done,total=len(lines),elapsed_seconds=time.time()-start,updated_unix=time.time()),indent=2)+'\n')
  print(f'progress {done}/{len(lines)} elapsed={time.time()-start:.1f}s',flush=True)
 with (OUT/'scale-cost.tsv').open('w') as dest:
  for idx,_ in enumerate(range(0,len(lines),32)):
   r=(shards/f'{idx:04d}-raw.tsv').read_text().splitlines();dest.write('\n'.join(r if idx==0 else r[1:])+'\n')
 (OUT/'scale-status.json').write_text(json.dumps(dict(state='measurement_complete',pid=os.getpid(),completed=done,total=len(lines),elapsed_seconds=time.time()-start,updated_unix=time.time()),indent=2)+'\n')
if __name__=='__main__':main()
