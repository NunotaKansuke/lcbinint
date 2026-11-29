"""One-worker resumable measurement of the frozen native adaptive kernel."""
import csv,json,os,subprocess,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'tests/diagnostics/results/recal2026/final-adaptive-vbm-six-panel-20261013'

def main():
 os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
 lines=(OUT/'runner-input.tsv').read_text().splitlines();start=time.time()
 shards=OUT/'shards';shards.mkdir(exist_ok=True)
 completed=0
 for index,offset in enumerate(range(0,len(lines),32)):
  inp=shards/f'{index:04d}-input.tsv';raw=shards/f'{index:04d}-raw.tsv';log=shards/f'{index:04d}.log'
  part=lines[offset:offset+32];inp.write_text('\n'.join(part)+'\n')
  def valid():
   if not raw.exists():return False
   rows=list(csv.DictReader(raw.open(),delimiter='\t'))
   return len(rows)==len(part) and [int(r['key']) for r in rows]==[int(s.split()[0]) for s in part]
  if not valid():
   if raw.exists():raw.rename(raw.with_suffix(f'.incomplete-{int(time.time())}.tsv'))
   with log.open('a') as stream:
    proc=subprocess.Popen([str(OUT/'runner'),str(inp),str(raw)],stdout=stream,stderr=stream,cwd=ROOT)
    (OUT/'status.json').write_text(json.dumps(dict(state='running',pid=os.getpid(),worker_pid=proc.pid,completed=completed,total=len(lines),shard=index,elapsed_seconds=time.time()-start,updated_unix=time.time()),indent=2)+'\n')
    try:code=proc.wait(timeout=32*30)
    except subprocess.TimeoutExpired:
     proc.kill();proc.wait();code=-9
   if code!=0 or not valid():
    (OUT/'status.json').write_text(json.dumps(dict(state='incomplete',shard=index,exit_code=code,completed=completed,total=len(lines),updated_unix=time.time()),indent=2)+'\n')
    raise RuntimeError(f'incomplete shard {index}, retained for diagnosis')
  completed+=len(part)
  (OUT/'status.json').write_text(json.dumps(dict(state='running',pid=os.getpid(),completed=completed,total=len(lines),elapsed_seconds=time.time()-start,updated_unix=time.time()),indent=2)+'\n')
  print(f'progress {completed}/{len(lines)} elapsed={time.time()-start:.1f}s',flush=True)
 with (OUT/'raw.tsv').open('w') as dest:
  for index,_ in enumerate(range(0,len(lines),32)):
   text=(shards/f'{index:04d}-raw.tsv').read_text().splitlines()
   dest.write('\n'.join(text if index==0 else text[1:])+'\n')
 (OUT/'status.json').write_text(json.dumps(dict(state='measurement_complete',pid=os.getpid(),completed=completed,total=len(lines),elapsed_seconds=time.time()-start,updated_unix=time.time()),indent=2)+'\n')
 print('measurement complete',flush=True)

if __name__=='__main__':main()
