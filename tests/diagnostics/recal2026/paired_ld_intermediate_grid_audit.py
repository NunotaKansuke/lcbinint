"""New grid phases using existing independent physical references."""
import json,os,hashlib,argparse
from pathlib import Path
from .probe_build import activate

def main():
 cli=argparse.ArgumentParser();cli.add_argument('--output',default='paired-ld-intermediate-grid-v1');args=cli.parse_args();lc=activate();n=lc._lcbinint;b=Path('tests/diagnostics/results/recal2026');source=b/'outer-phase-short-gap-final-v2/summary.json';saved=json.loads(source.read_text())['rows'][175:];unique={}
 for r in saved:
  i=r['input'];key=tuple(i[k] for k in ['s','q','x','y','rho'])+(r['c'],);unique.setdefault(key,r)
 rows=[];out=b/args.output;out.mkdir(exist_ok=False)
 for old in unique.values():
  i=old['input'];c=old['c']
  for bins in [20,40]:
   opts=lc.Options(source_bins=bins,max_source_bins=bins,mode=1,point_source_threshold=0.,hexadecapole_threshold=0.,adaptive_hex_threshold=0.);kw=dict(s=i['s'],q=1/i['q'],rho=i['rho'],limb_darkening=n.LimbDarkening(c,0),options=opts)
   got=n.binary_flux_estimate(i['x'],i['y'],**kw)
   os.environ['LCBININT_DIAGNOSTIC_DISABLE_PAIRED_SADDLE']='1'
   before=n.binary_flux_estimate(i['x'],i['y'],**kw)
   os.environ.pop('LCBININT_DIAGNOSTIC_DISABLE_PAIRED_SADDLE',None)
   assert got['magnification']==before['magnification']==n.binary_ray_shooting(i['x'],i['y'],**kw)
   assert got['extra_map_evaluations']==before['extra_map_evaluations']==0
   err=abs(got['magnification']-old['reference']);rows.append(dict(input=i,c=c,nbin=bins,actual_error=err,reference=old['reference'],before_estimate=before['error_indicator'],before_ratio=before['error_indicator']/err,indicator_over_error=got['error_indicator']/err,**got))
 (out/'summary.json').write_text(json.dumps(dict(rows=rows,reference_source=str(source),reference_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),native_sha256=hashlib.sha256(Path(n.__file__).read_bytes()).hexdigest(),scope='62 profiles at unseen nbin20/40, cached independent physical references, same binary disabled/enabled pair model'),indent=2)+'\n')
 print('cases',len(rows),'max additional deficit',max(max(r['actual_error']-r['error_indicator'],0)-max(r['actual_error']-r['before_estimate'],0) for r in rows))
if __name__=='__main__':main()
