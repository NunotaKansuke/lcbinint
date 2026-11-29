from pathlib import Path
import json,sys,hashlib,csv,os
import numpy as np
P=Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR']=str(P/'mpl')
LIBS=['vbm_geometry','autodiff_vbm','lcbinint','microjax','microlux'];FULL=['vbm_full','autodiff_full'];info=json.loads((P/'inputs.json').read_text());profiles=['uniform','paper_ld'];data={};quality=[]
for lib in LIBS+FULL:
 for d in info['datasets']:
  for profile in profiles:
   path=P/'shards'/lib/(d['name']+'__'+profile+'.json')
   if path.exists():
    r=json.loads(path.read_text());assert len(r['samples_seconds'])==7;assert r['n']==d['n'];assert np.median(r['samples_seconds'])==r['median_seconds'];a=np.load(path.with_suffix('.npz'));assert a['values'].shape==(7,d['n']);assert a['times'].shape==(d['n'],);assert r['finite_last']==int(np.isfinite(a['values'][-1]).sum());data[lib,d['name'],profile]=r
complete=len(data)==252
if not complete and '--partial' not in sys.argv:raise RuntimeError(f'incomplete: {len(data)}/252')

def stat(values):
 a=np.asarray(values);return {'n':len(a),'median':float(np.median(a)),'q25':float(np.quantile(a,.25)),'q75':float(np.quantile(a,.75))} if len(a) else {'n':0}
common=[d['name'] for d in info['datasets'] if all((lib,d['name'],pr) in data and data[lib,d['name'],pr]['finite_all_repeats'] for lib in LIBS for pr in profiles)]
ratios={};times={};ldcost={};fullstats={};relative_to_ad={}
for selection,names in [('all_executions',[d['name'] for d in info['datasets']]),('common_finite',common)]:
 ratios[selection]={};times[selection]={};ldcost[selection]={}
 for lib in LIBS:
  for pr in profiles:
   ids=[n for n in names if (lib,n,pr) in data and ('lcbinint',n,pr) in data]
   ratios[selection][lib+'/'+pr]=stat([data[lib,n,pr]['median_seconds']/data['lcbinint',n,pr]['median_seconds'] for n in ids]);times[selection][lib+'/'+pr]=stat([data[lib,n,pr]['median_seconds'] for n in ids])
  ids=[n for n in names if all((lib,n,pr) in data for pr in profiles)]
  ldcost[selection][lib]=stat([np.median(np.asarray(data[lib,n,'paper_ld']['samples_seconds'])/data[lib,n,'uniform']['samples_seconds']) for n in ids])
for lib in LIBS:
 for pr in profiles:
  ids=[d['name'] for d in info['datasets'] if (lib,d['name'],pr) in data and ('autodiff_vbm',d['name'],pr) in data]
  relative_to_ad[lib+'/'+pr]=stat([data[lib,n,pr]['median_seconds']/data['autodiff_vbm',n,pr]['median_seconds'] for n in ids])
for pr in profiles:
 ids=[d['name'] for d in info['datasets'] if all((lib,d['name'],pr) in data for lib in FULL)]
 fullstats[pr]={'vbm_over_autodiff':stat([data['vbm_full',n,pr]['median_seconds']/data['autodiff_full',n,pr]['median_seconds'] for n in ids]),'median_seconds':{lib:stat([data[lib,n,pr]['median_seconds'] for n in ids]) for lib in FULL}}
for d in info['datasets']:
 for pr in profiles:
  lcpath=P/'shards/lcbinint'/(d['name']+'__'+pr+'.npz')
  if not lcpath.exists():continue
  ref=np.load(lcpath)['values'][-1]
  for lib in LIBS+FULL:
   if (lib,d['name'],pr) not in data:continue
   values=np.load(P/'shards'/lib/(d['name']+'__'+pr+'.npz'))['values'][-1];valid=np.isfinite(values)&np.isfinite(ref);rel=abs(values[valid]-ref[valid])/np.maximum(abs(ref[valid]),1e-300)
   quality.append({'dataset':d['name'],'profile':pr,'library':lib,'n':len(values),'finite':int(valid.sum()),'median_relative_difference_to_lc':float(np.median(rel)) if len(rel) else None,'p95_relative_difference_to_lc':float(np.quantile(rel,.95)) if len(rel) else None,'max_relative_difference_to_lc':float(np.max(rel)) if len(rel) else None})
summary={'measurement_complete':complete,'conditions':len(data),'expected_conditions':252,'event':'KB230598','datasets':18,'epochs':info['total_epochs'],'rounds':7,'common_finite_datasets':common,'ratio_definition':'median per-dataset time ratios; other/lcbinint >1 means lcbinint faster; each telescope dataset has weight 1','ratios':ratios,'relative_time_to_autodiff':relative_to_ad,'times':times,'ld_cost':ldcost,'full_api':fullstats,'quality':quality,'timings':{'/'.join(k):v for k,v in data.items()},'scientific_accuracy_certified':False}
(P/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
with (P/'timings.tsv').open('w') as f:
 w=csv.writer(f,delimiter='\t',lineterminator='\n');w.writerow(['library','dataset','profile','ld','n','padded_evaluations','median_seconds','q25_seconds','q75_seconds','finite'])
 for (lib,name,pr),r in data.items():w.writerow([lib,name,pr,r['ld'],r['n'],r['evaluated_epochs_per_call'],r['median_seconds'],r['q25_seconds'],r['q75_seconds'],r['finite_last']])

def fmt(s):return '—' if not s['n'] else f"{s['median']:.3g}× [{s['q25']:.3g}, {s['q75']:.3g}]"
lines=['# KB230598: 視差・Kepler軌道込みの増光率API比較','',f"測定完了={complete}。18観測系列・77,843点、元のlegacyチェーンの最良同時標本を固定。再フィット・NUTS・座標系最適化なし。条件{len(data)}/252、各7反復、CPU0・float64。",'', '## 比較する範囲','', '全5実装の主表は、公式公開BinaryLightCurveKeplerが返した時刻別の光源位置と連星間隔を同じ入力にして、各実装の公開増光率APIを呼んだ時間。視差・Kepler軌道を無視した静的近似ではない。幾何の準備とhost/device入力作成は計時外。呼出し・chunking・出力同期は計時内。', '', '通常のLightCurve全モデルAPIも比較するため、公式VBMとautodiff-vbmのBinaryLightCurveKeplerを別表で測定。こちらは軌道・視差計算を含む。lcbinintの通常LightCurveは現状この動的モデルに対応しないため、LC全モデルAPIを測ったかのように混ぜない。', '', '公開API: VBM BinaryMag2、autodiff-vbm binary_mag_from_trajectory / binary_mag_limb_darkening_from_trajectory、MicroLUX binary_mag_from_trajectory（時刻別s対応）、MicroJAX mag_binary(backend="cpu")、lcbinint binary_algebraic_boundary_batch_ffi。後2者はsがscalar入力なのでJAX lax.mapで各時刻の公開APIを呼ぶ。特別な高速経路の追加・solver変更は行っていない。このscalar/batch境界の差もAPI実行時間に含まれる。', '', '全実装で256点chunkへ揃え、端数は最終時刻を繰り返してpaddingし、出力を元の点数に戻した。padding分も実行時間に含む。初回時間を別記録し、1回warmup後にLDなし／ありを交互の順序で7回。定常時間は同じ入力に対する再呼び出しと内部cache再利用を含む。', '', 'LDなしと、バンド別の実イベントlinear LD（I=0.5281,V/MOA-V=0.70025,MOA-Red=0.614175）を比較。指定可能なAPIではatol=rtol=1e-3。MicroJAXの公開CPU APIは固定設定で同じ誤差の達成を保証しない。', '', '## 幾何固定・公開増光率APIの速度倍率','', '各系列で7回の時間中央値を取り、系列ごとの「相手 / lcbinint」の倍率を計算。その18系列間の中央値と四分位範囲を示す。1超ならlcbinintが速い。系列は同じイベントの重なる観測であり独立なイベント標本ではない。合計時間や観測点数で重み付けしない。', '', '| 相手 | LDなし | バンド別LDあり |','|---|---:|---:|']
for lib in LIBS:
 if lib!='lcbinint':lines.append(f"| {lib} | {fmt(ratios['all_executions'][lib+'/uniform'])} | {fmt(ratios['all_executions'][lib+'/paper_ld'])} |")
lines+=['',f"全5実装・両LDの全反復で有限だった共通系列数: {len(common)}/18。共通集合の集計はsummary.jsonに保存。有限であることは精度認証ではない。",'', '## 軌道計算も含む公開LightCurveKepler API','', '| 統計 | LDなし | LDあり |','|---|---:|---:|',f"| VBM / autodiff-vbm の系列間中央値 [IQR] | {fmt(fullstats['uniform']['vbm_over_autodiff'])} | {fmt(fullstats['paper_ld']['vbm_over_autodiff'])} |",'', 'この表は1超ならautodiff-vbmが速い。上の5実装の表とは計測境界が異なる。','', '## LDの追加コスト','', '| 実装 | LDあり / LDなし の中央値 [IQR] |','|---|---:|']
for lib in LIBS:lines.append(f"| {lib} | {fmt(ldcost['all_executions'][lib])} |")
lines+=['','## 値の診断（LCとの相対差。LCは真値ではない）','','| 実装 | LDなし・有限点数／最大相対差 | LDあり・有限点数／最大相対差 |','|---|---:|---:|']
for lib in LIBS+FULL:
 cells=[]
 for pr in profiles:
  qs=[q for q in quality if q['library']==lib and q['profile']==pr];finite=sum(q['finite'] for q in qs);diffs=[q['max_relative_difference_to_lc'] for q in qs if q['max_relative_difference_to_lc'] is not None];cells.append(f"{finite}/77843; {max(diffs)*100:.4g}%" if diffs else '—')
 lines.append(f"| {lib} | {cells[0]} | {cells[1]} |")
lines+=['', 'NaNや許容誤差以上の不一致があれば、時間の順位を同精度・正しい出力の順位と解釈しない。LCの全域support認証は未実装で、有限出力や他実装との一致も独立認証ではない。MicroLUXのLDは固定10円環で、tolの指定だけではLD積分誤差が保証されない。warningや容量上限は各libraryのlogに残した。', '', '## 来歴・再現','', 'inputs.json、epochs.npz、geometry/*.npz、manifest.jsonにデータpath/hash、モデル、観測時刻、軌道幾何と計測境界を固定。外部ソース・nativeはexternal-provenance.jsonとprovenance_checks.jsonで確認。geometry gateは32点で全5実装の最大相対差0.009%未満、公式VBM対ADの座標差約1.4e-12以下。', '', 'worker.pyはdataset/profileごとのshardへ全7反復の数値出力と生タイミングを保存。coordinator.pyは1 worker、CPU0固定、8GiB RSSと900秒/進捗呼出しの監視。完了shardは再利用できる。分析だけの再生成はanalyze.py。元のイベント・統合版・solver実装には変更を加えていない。']
main=['## autodiff-vbmを1とした実行時間倍率','', '系列ごとの時間比を取ってから18系列の中央値とIQRを計算。1超は追加時間で、速度向上倍率ではない。', '', '| 実装 | LDなし | バンド別LDあり |','|---|---:|---:|']
for lib in LIBS:main.append(f"| {lib} | {fmt(relative_to_ad[lib+'/uniform'])} | {fmt(relative_to_ad[lib+'/paper_ld'])} |")
idx=lines.index('## 幾何固定・公開増光率APIの速度倍率');lines[idx:idx]=main+['']
(P/'REPORT.md').write_text('\n'.join(lines)+'\n')
(P/'validation.json').write_text(json.dumps({'measurement_complete':complete,'conditions':len(data),'expected_conditions':252,'seven_samples_each':True,'shapes_and_medians_passed':True,'physical_model':'annual parallax + full Kepler; no static substitution','scope_separation':'geometry-fixed public APIs vs full public Kepler APIs','scientific_accuracy_certified':False},indent=2)+'\n')
if complete:
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
 compare=[lib for lib in LIBS if lib!='lcbinint']
 for ax,pr in zip(axes,profiles):
  vals=[ratios['all_executions'][lib+'/'+pr] for lib in compare];y=np.array([v['median'] for v in vals]);ax.errorbar(np.arange(4),y,yerr=np.array([[v['median']-v['q25'] for v in vals],[v['q75']-v['median'] for v in vals]]),fmt='o');ax.axhline(1,color='gray',linestyle='--');ax.set_yscale('log');ax.set_xticks(np.arange(4),['VBM','autodiff-vbm','MicroJAX','MicroLUX'],rotation=20);ax.set_xlabel('Uniform' if pr=='uniform' else 'Band-specific linear LD');ax.set_ylabel('Other / lcbinint time\nAcross-dataset median and IQR (n=18)')
 for ext in ['png','pdf']:fig.savefig(P/('speed_ratios.'+ext))
 plt.close(fig)
print('analysis',len(data),'conditions; complete',complete,flush=True)
