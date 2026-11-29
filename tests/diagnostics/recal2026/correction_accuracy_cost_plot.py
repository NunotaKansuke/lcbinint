"""Render measured per-input error/cost curves, with default matplotlib style."""
from pathlib import Path
import os
CACHE=Path(__file__).resolve().parents[3]/'tests/diagnostics/results/recal2026/correction-accuracy-cost-20261013/mpl-cache'
CACHE.mkdir(exist_ok=True)
os.environ['MPLCONFIGDIR']=str(CACHE)
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
OUT=Path(__file__).resolve().parents[3]/'tests/diagnostics/results/recal2026/correction-accuracy-cost-20261013'
def main():
 d=pd.read_csv(OUT/'joined-curves.tsv',sep='\t')
 for profile in ['uniform','linear']:
  fig,axs=plt.subplots(2,2,figsize=(11,8))
  ids=sorted(d.loc[d.profile==profile,'sample_id'].unique())[:4]
  for ax,k in zip(axs.flat,ids):
   rows=d[d.sample_id==k]
   for version in ['pre-bennett','bennett','corrected']:
    for method in ['cartesian','polar']:
     r=rows[(rows.version==version)&(rows.method==method)&(rows['mode']=='fixed')].sort_values('nbin')
     r=r[(r.ms>0)&(r.error>0)]
     ax.loglog(r.ms,r.error,'-' if method=='cartesian' else '--',label=f'{version}, {method}')
   r=rows[rows['mode']=='adaptive']
   ax.loglog(r.ms,r.error,'o',label='adaptive request')
   ax.set_xlabel(f'Kernel time [ms], input {k}')
   ax.set_ylabel('Actual relative error')
  axs.flat[0].legend(fontsize=8)
  fig.tight_layout()
  fig.savefig(OUT/f'error-cost-{profile}.png',dpi=150)
  fig.savefig(OUT/f'error-cost-{profile}.pdf')
  plt.close(fig)
if __name__=='__main__':main()
