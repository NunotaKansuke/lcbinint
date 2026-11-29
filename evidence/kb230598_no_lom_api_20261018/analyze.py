from pathlib import Path
import os,json,csv,sys,hashlib
P=Path(__file__).resolve().parent;os.environ['MPLCONFIGDIR']=str(P/'mpl')
import numpy as np
LIBS=['vbm','autodiff_vbm','lcbinint','microjax','microlux'];profiles=['uniform','paper_ld'];info=json.loads((P/'inputs.json').read_text());epochs=np.load(info['epochs_path']);data={};quality=[]
for lib in LIBS:
 for d in info['datasets']:
  for pr in profiles:
   f=P/'shards'/lib/(d['name']+'__'+pr+'.json')
   if not f.exists():continue
   r=json.loads(f.read_text());a=np.load(f.with_suffix('.npz'));assert len(r['samples_seconds'])==7;assert a['values'].shape==(7,d['n']);np.testing.assert_array_equal(a['times'],epochs[d['name']]);assert float(np.median(r['samples_seconds']))==r['median_seconds'];assert r['finite_last']==int(np.isfinite(a['values'][-1]).sum());data[lib,d['name'],pr]=r
complete=len(data)==180
if not complete and '--partial' not in sys.argv:raise RuntimeError(f'incomplete {len(data)}/180')
def stat(a):
 a=np.array(a);return {'n':len(a),'median':float(np.median(a)),'q25':float(np.quantile(a,.25)),'q75':float(np.quantile(a,.75))} if len(a) else {'n':0}
def fmt(s):return '—' if not s['n'] else f"{s['median']:.3g}× [{s['q25']:.3g}, {s['q75']:.3g}]"
common=[d['name'] for d in info['datasets'] if all((lib,d['name'],pr) in data and data[lib,d['name'],pr]['finite_all_repeats'] for lib in LIBS for pr in profiles)];ratios={};vs_lc={};times={};ldcost={}
for selection,names in [('all_executions',[d['name'] for d in info['datasets']]),('common_finite',common)]:
 ratios[selection]={};vs_lc[selection]={};times[selection]={};ldcost[selection]={}
 for lib in LIBS:
  for pr in profiles:
   names_ad=[n for n in names if (lib,n,pr) in data and ('autodiff_vbm',n,pr) in data];names_lc=[n for n in names if (lib,n,pr) in data and ('lcbinint',n,pr) in data]
   ratios[selection][lib+'/'+pr]=stat([data[lib,n,pr]['median_seconds']/data['autodiff_vbm',n,pr]['median_seconds'] for n in names_ad]);vs_lc[selection][lib+'/'+pr]=stat([data[lib,n,pr]['median_seconds']/data['lcbinint',n,pr]['median_seconds'] for n in names_lc]);times[selection][lib+'/'+pr]=stat([data[lib,n,pr]['median_seconds'] for n in names if (lib,n,pr) in data])
  ids=[n for n in names if all((lib,n,pr) in data for pr in profiles)];ldcost[selection][lib]=stat([np.median(np.array(data[lib,n,'paper_ld']['samples_seconds'])/data[lib,n,'uniform']['samples_seconds']) for n in ids])
for d in info['datasets']:
 for pr in profiles:
  lcpath=P/'shards/lcbinint'/(d['name']+'__'+pr+'.npz')
  if not lcpath.exists():continue
  ref=np.load(lcpath)['values'][-1]
  for lib in LIBS:
   if (lib,d['name'],pr) not in data:continue
   a=np.load(P/'shards'/lib/(d['name']+'__'+pr+'.npz'))['values'][-1];valid=np.isfinite(a)&np.isfinite(ref);rel=abs(a[valid]-ref[valid])/np.maximum(abs(ref[valid]),1e-300);quality.append({'dataset':d['name'],'profile':pr,'library':lib,'n':len(a),'finite':int(np.isfinite(a).sum()),'median_relative_difference_to_lc':float(np.median(rel)) if len(rel) else None,'p95_relative_difference_to_lc':float(np.quantile(rel,.95)) if len(rel) else None,'max_relative_difference_to_lc':float(max(rel)) if len(rel) else None})
summary={'measurement_complete':complete,'conditions':len(data),'expected_conditions':180,'datasets':18,'epochs':info['total_epochs'],'physical_model':'annual parallax retained, LOM removed, constant s','timing_scope':'parallax trajectory plus whole-series public magnification API; no external epoch loop/chunking/padding','rounds':7,'common_finite_datasets':common,'relative_time_to_autodiff':ratios,'ratio_vs_lcbinint':vs_lc,'times':times,'ld_cost':ldcost,'quality':quality,'timings':{'/'.join(k):v for k,v in data.items()},'scientific_accuracy_certified':False};(P/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
with (P/'timings.tsv').open('w') as f:
 w=csv.writer(f,delimiter='\t',lineterminator='\n');w.writerow(['library','dataset','profile','ld','n','median_seconds','q25_seconds','q75_seconds','finite'])
 for (lib,name,pr),r in data.items():w.writerow([lib,name,pr,r['ld'],r['n'],r['median_seconds'],r['q25_seconds'],r['q75_seconds'],r['finite_last']])
lines=['# KB230598: LOMなしの一括公開API比較','',f"測定完了={complete}、条件{len(data)}/180。18系列・77,843点、各7反復、1 CPU、float64。元チェーンの同じ最良同時標本を使い、LOMだけを外してsを固定した。視差は保持。再フィット・NUTSなし。LOMなしモデルが観測を同じ精度でfitするという主張ではない。",'', '## 公開APIと計時境界','', '各系列の実際の全時刻を一回で渡す。外側の時刻ループ、JAX lax.mapによる1時刻API反復、chunking、paddingは使わない。各実装の内部schedulerや積分ループはその公開APIの通常動作。', '', 'VBMとautodiff-vbmはBinaryLightCurveParallax。LCはbinary_algebraic_boundary_batch_ffi、MicroJAXはmag_binary(backend="cpu")、MicroLUXはbinary_mag_from_trajectory。後3者はpublic BinaryLightCurveParallaxの返す軌跡を共通利用するJIT関数に合成。不要なAD増光率出力は除去され、optimized HLOでADのFFI custom callが含まれないことを32点の両LDで確認した。LCの最適化済みHLOには単一のLCバッチFFIがある。', '', '全実装で視差による軌跡計算と増光率を計時内に含める。model構築、host/device入力準備、返却値の解析は計時外。JAX出力は同期してから時計を止める。モデルパラメータは固定した定常再呼び出しで、内部cache再利用を含む。各系列の初回呼び出しを別記録し、追加warmup1回の後、LD有無を交互順で7回測定。系列間でJAX cacheを解放して実点数ごとの実行プログラム保持メモリを制限した。', '', '指定可能なAPIではatol=rtol=1e-3。MicroJAXの公開CPU APIは固定規則で要求tolを指定できない。LDなしと実バンド別linear係数 I=0.5281,V/MOA-V=0.70025,MOA-Red=0.614175。', '', '## 実行時間倍率（autodiff-vbm=1）','', '各系列の7回の時間中央値から比を取り、その系列間中央値 [第1四分位,第3四分位] を示す。1より大きいほど遅い。合計時間・点数重みを使わず18系列を等重みとする。同一イベントの系列であり18の独立イベントではない。IQRは系列間の広がりで、信頼区間ではない。', '', '| 実装 | LDなし | バンド別LDあり |','|---|---:|---:|']
for lib in LIBS:lines.append(f"| {lib} | {fmt(ratios['all_executions'][lib+'/uniform'])} | {fmt(ratios['all_executions'][lib+'/paper_ld'])} |")
lines+=['',f"全5実装・両LD・全反復が有限の共通系列数: {len(common)}/18。共通集合の倍率もsummary.jsonに保存。",'', '## lcbinintを基準にした倍率','', '相手の時間 / LC時間。1超ならLCが速い。', '', '| 相手 | LDなし | LDあり |','|---|---:|---:|']
for lib in LIBS:
 if lib!='lcbinint':lines.append(f"| {lib} | {fmt(vs_lc['all_executions'][lib+'/uniform'])} | {fmt(vs_lc['all_executions'][lib+'/paper_ld'])} |")
lines+=['', '## LD追加コスト','', '同じ反復番号のLDあり/なし時間比を7回の中央値とし、さらに系列間中央値とIQRを算出。','', '| 実装 | LDあり / なし |','|---|---:|']
for lib in LIBS:lines.append(f"| {lib} | {fmt(ldcost['all_executions'][lib])} |")
lines+=['','## 値の診断','', 'LCに対する相対差であり、LCを真値とは扱わない。','', '| 実装 | LDなし・有限点数／最大相対差 | LDあり・有限点数／最大相対差 |','|---|---:|---:|']
for lib in LIBS:
 cells=[]
 for pr in profiles:
  qs=[q for q in quality if q['library']==lib and q['profile']==pr];diffs=[q['max_relative_difference_to_lc'] for q in qs if q['max_relative_difference_to_lc'] is not None];cells.append(f"{sum(q['finite'] for q in qs)}/77843; {max(diffs)*100:.4g}%" if diffs else '—')
 lines.append(f"| {lib} | {cells[0]} | {cells[1]} |")
lines+=['', '同一要求tolは同一達成精度を保証しない。LCの全域coverage認証は未実装。MicroLUXのLDは固定10円環。有限性・value convergenceだけで全域網羅性や独立精度を認証しない。', '', '## 来歴と再現','', 'inputs.jsonは前の実イベント比較と同じ観測ファイルのhash・モデル標本を指し、vbm_vectorを9パラメータへ切り詰めLOMだけを除去。epochs_pathとsha256に元の77,843時刻を固定。native/sourceは既存の同一実装を使用し、特別なkernel・selectorの変更はない。common.py、worker.py、coordinator.py、manifest.json、gate.json、optimized_*.txt、全shardに実行条件と証拠を保存。', '', 'coordinator.pyは1 worker、CPU0固定、8GiB RSS、900秒/進捗呼出し監視。計測済みshardは再開に使える。analyze.pyは再計算なしで統計・図を再生成する。元のイベントや統合版、solverは変更していない。']
(P/'REPORT.md').write_text('\n'.join(lines)+'\n');(P/'validation.json').write_text(json.dumps({'measurement_complete':complete,'conditions':len(data),'expected_conditions':180,'seven_samples_each':True,'exact_epoch_arrays_verified':True,'no_padding_or_chunking':True,'parallax_included_lom_removed':True,'whole_series_api_calls':True,'scientific_accuracy_certified':False},indent=2)+'\n')
if complete:
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
 for ax,pr in zip(axes,profiles):
  vals=[ratios['all_executions'][lib+'/'+pr] for lib in LIBS];y=np.array([v['median'] for v in vals]);ax.errorbar(np.arange(5),y,yerr=np.array([[v['median']-v['q25'] for v in vals],[v['q75']-v['median'] for v in vals]]),fmt='o');ax.axhline(1,color='gray',linestyle='--');ax.set_yscale('log');ax.set_xticks(np.arange(5),['VBM','autodiff-vbm','lcbinint','MicroJAX','MicroLUX'],rotation=25);ax.set_xlabel('Uniform' if pr=='uniform' else 'Band-specific linear LD');ax.set_ylabel('Time / autodiff-vbm time\nAcross-dataset median and IQR (n=18)')
 for ext in ['png','pdf']:fig.savefig(P/('relative_times.'+ext))
 plt.close(fig)
print('analyzed',len(data),'conditions; complete',complete,flush=True)
