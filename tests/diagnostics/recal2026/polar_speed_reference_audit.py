"""Bounded VBM rechecks of the three saved-reference disagreement rows."""
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path
import VBMicrolensing
from polar_local_adaptive_check import ROOT


def calculate(inp, tolerance, queue):
    s,q,rho,x,y,c = [float(inp[k]) for k in ('s','q','rho','time','y','c')]
    v = VBMicrolensing.VBMicrolensing()
    v.a1=c
    v.RelTol=tolerance
    v.Tol=1e-12
    magnitude=(v.BinaryMagDark if c else v.BinaryMag)(s,q,-x,y,rho,1e-12)
    queue.put(dict(magnification=magnitude))


def main():
    os.sched_setaffinity(0,{0})
    inputs={r['geom_id']:r for r in csv.DictReader(
        (ROOT/'figures/recal2026/adaptive-vbm-six-panel-20261014/inputs.tsv').open(),delimiter='\t')}
    output=ROOT/'tests/diagnostics/results/recal2026/polar-speed-20261014/reference-rechecks.json'
    rows=[]
    for key in ('1361','1366','3486'):
        inp=inputs[key]
        for tolerance in (1e-6,1e-8):
            queue=mp.Queue()
            process=mp.Process(target=calculate,args=(inp,tolerance,queue))
            process.start()
            process.join(10)
            if process.is_alive():
                process.terminate()
                process.join()
                result=dict(status='unresolved_timeout')
            elif process.exitcode!=0 or queue.empty():
                result=dict(status='unresolved_failure')
            else:
                result=dict(status='completed',**queue.get())
            queue.close()
            row=dict(id=key,input=inp,tolerance=tolerance,absolute_tolerance=1e-12,
                saved_reference=float(inp['reference']),**result)
            rows.append(row)
            output.write_text(json.dumps(rows,indent=2)+'\n')
            print(row['id'],row['tolerance'],row['status'],row.get('magnification'),flush=True)


if __name__=='__main__':
    main()
