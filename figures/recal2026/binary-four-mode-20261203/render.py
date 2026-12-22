"""Render the four current binary API benchmarks in the paper six-panel format."""
import csv, json, sys
from pathlib import Path
import numpy as np

out = Path(__file__).resolve().parent
root = out.parents[2]
sys.path.insert(0, str(root/'tests/diagnostics/recal2026'))
import paper_six_panel_style as style
from matplotlib import pyplot as plt, colors

raw=[]
for p in sorted(out.glob('*-[01].tsv')):
    if p.name.startswith('pilot'):continue
    with p.open() as f:raw.extend(csv.DictReader(f,delimiter='\t'))
assert len(raw)==28864 and len({(r['geom_id'],r['target'],r['grad']) for r in raw})==len(raw)
bounds = 2.**np.arange(-6,7)
style.SPEED_BOUNDARIES=bounds
palette=[colors.to_hex(plt.get_cmap('RdBu_r')(x)) for x in np.linspace(.035,.965,len(bounds)+1)]
palette[7]='#ffffff'
style.SPEED_COLOURS=tuple(palette)
style.SPEED_LABELS=tuple(['<1/64']+[f'1/{2**-i}' if i<0 else str(2**i) for i in range(-6,6)]+['≥64'])
panels=[('q','rho'),('a_finite','rho'),('a_finite','q')]
labels={'q':'$q$','rho':r'$\rho$','a_finite':r'$A_{\rm fs}$'}
defaults={'q':(1e-4,1.),'rho':(3e-5,1.),'a_finite':(1.,1e5)}
summary=[]
for c,grad in [(c,g) for c in ('uniform','linear') for g in (0,1)]:
    for tol in (1e-3,1e-4):
        rows=[r for r in raw if r['profile']==c and int(r['grad'])==grad and float(r['target'])==tol]
        records=[];failed=[]
        for r in rows:
            pos={k:float(r[k]) for k in defaults}
            if r['message'] or (r['converged']!='1' or (grad and r['valid']!='1')): failed.append(pos)
            if r['message'] or not np.isfinite(float(r['error'])):continue
            rec=dict(**pos,ratio=float(r['ratio']),error=float(r['error']))
            if not all(np.isfinite(list(rec.values()))):raise ValueError(r)
            records.append(rec)
        errs=np.array([r['error'] for r in records]);ratios=np.array([r['ratio'] for r in records])
        summary.append(dict(profile=c,gradient=grad,valid_gradients=sum(r['valid']=='1' for r in rows) if grad else None, grad_diff_p95=float(np.percentile([float(r['grad_difference']) for r in rows if r['valid']=='1' and np.isfinite(float(r['grad_difference']))],95)) if grad else None,reltol=tol,attempted=len(rows),finite=len(records),unconverged_or_exception=len(failed),above_tolerance=int(sum(errs>tol)),median_ratio=np.median(ratios),win_fraction=np.mean(ratios>1),p95_error=np.percentile(errs,95),max_error=max(errs)))
        qualified=[r for r in rows if not r['message'] and r['converged']=='1' and
                   (not grad or r['valid']=='1') and float(r['error'])<=tol and float(r['vbm_error'])<=tol]
        summary[-1].update(qualified=len(qualified),qualified_win_fraction=float(np.mean([float(r['ratio'])>1 for r in qualified])),
                           lc_unconverged=sum(r['converged']!='1' for r in rows), comparator_above_tol=sum(float(r['vbm_error'])>tol for r in rows if not r['message']))
        allpos=[{k:float(r[k]) for k in defaults} for r in rows]
        edges={k:style._log_edges(allpos,k,*limits) for k,limits in defaults.items()}
        style.ERROR_BOUNDARIES=tol*np.array([.1,.2,.5,1,2,5,10])
        style.ERROR_LABELS=tuple([f'<{style.ERROR_BOUNDARIES[0]:g}']+[f'{v:g}' for v in style.ERROR_BOUNDARIES[:-1]]+[f'≥{style.ERROR_BOUNDARIES[-1]:g}'])
        fig=plt.figure(figsize=(15.5,9.2))
        grid=fig.add_gridspec(4,3,height_ratios=(1,.15,1,.15),hspace=.85,wspace=.23,left=.075,right=.97,top=.90,bottom=.10)
        for level,kind in [(0,'speed'),(2,'error')]:
            for j,(kx,ky) in enumerate(panels):
                ax=fig.add_subplot(grid[level,j]);xe,ye=edges[kx],edges[ky]
                style._draw_map(ax,records,kx,ky,xe,ye,8,kind)
                style._format_axis(ax,labels[kx],labels[ky])
                if failed:
                    hist=np.histogram2d([r[kx] for r in failed],[r[ky] for r in failed],bins=(xe,ye))[0]
                    ix,iy=np.nonzero(hist)
                    ax.scatter(np.sqrt(xe[:-1]*xe[1:])[ix],np.sqrt(ye[:-1]*ye[1:])[iy],marker='x',s=16,c='black',linewidths=.8)
            bar=fig.add_subplot(grid[level+1,:])
            if kind=='speed':
                style._add_colourbar(fig,bar,style.SPEED_COLOURS,style.SPEED_LABELS,('Median autodiff-VBM / lcbinint time' if grad else 'Median VBM / lcbinint time')+'  (above 1 favors lcbinint)')
            else:
                style._add_colourbar(fig,bar,style.ERROR_COLOURS,style.ERROR_LABELS,r'95th percentile of $|A-A_{\rm ref}|/A_{\rm ref}$  (lower bin edges)')
        title='Uniform source' if c=='uniform' else 'Linear limb darkening ($c=0.5$)'
        fig.suptitle(title+(' · value + gradient' if grad else ' · value')+rf', $\epsilon_{{\rm rel}}=10^{{{int(np.log10(tol))}}}$',y=.97)
        note='Gray: fewer than 8 measurements in the bin.'
        if failed:note+='   ×: at least one unconverged, invalid gradient, or failed evaluation.'
        fig.text(.5,.025,note,ha='center',fontsize=10)
        stem=f'{c}_{"gradient" if grad else "value"}_{tol:.0e}'
        fig.savefig(out/(stem+'.pdf'),bbox_inches='tight')
        fig.savefig(out/(stem+'.png'),dpi=150,bbox_inches='tight')
        plt.close(fig)
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
