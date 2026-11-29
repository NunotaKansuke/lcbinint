from pathlib import Path
import os,json,csv,hashlib
P=Path(__file__).resolve().parent;os.environ['MPLCONFIGDIR']=str(P/'mpl')
import numpy as np
libs=['lcbinint','vbm','autodiff_vbm','microjax','microlux'];profiles=['uniform','paper_ld'];info=json.loads((P/'inputs.json').read_text());epochs=np.load(info['epochs_path']);data={};quality=[]
for lib in libs:
 for d in info['datasets']:
  for pr in profiles:
   f=P/'shards'/lib/(d['name']+'__'+pr+'.json')
   if not f.exists():continue
   r=json.loads(f.read_text());raw=np.load(f.with_suffix('.npz'));assert len(r['samples_seconds'])==9;assert raw['values'].shape==(9,d['n']);np.testing.assert_array_equal(raw['times'],epochs[d['name']]);assert np.median(r['samples_seconds'])==r['median_seconds'];assert r['finite_all_repeats']==bool(np.isfinite(raw['values']).all());data[lib,d['name'],pr]=r
assert len(data)==180,len(data)
def stat(a):
 a=np.asarray(a);return {'n':len(a),'median':float(np.median(a)),'q25':float(np.quantile(a,.25)),'q75':float(np.quantile(a,.75))}
common=[d['name'] for d in info['datasets'] if all(data[lib,d['name'],pr]['finite_all_repeats'] for lib in libs for pr in profiles)];assert common
ratios={};times={};ldcost={}
for lib in libs:
 for pr in profiles:
  ratios[lib+'/'+pr]=stat([data[lib,n,pr]['median_seconds']/data['lcbinint',n,pr]['median_seconds'] for n in common]);times[lib+'/'+pr]=stat([data[lib,n,pr]['median_seconds'] for n in common])
 ldcost[lib]=stat([np.median(np.asarray(data[lib,n,'paper_ld']['samples_seconds'])/data[lib,n,'uniform']['samples_seconds']) for n in common])
for d in info['datasets']:
 for pr in profiles:
  ref=np.load(P/'shards/lcbinint'/(d['name']+'__'+pr+'.npz'))['values'][-1]
  prior=np.load(P.parent/'default_api_route_audit_20261019/optimized-values.npz')[d['name']+'__'+pr+'__ordinary'];np.testing.assert_array_equal(ref,prior)
  prior_flags=np.load(P.parent/'default_api_route_audit_20261019/optimized-flags.npz');lc_flags=np.load(P/'shards/lcbinint'/(d['name']+'__'+pr+'.npz'))
  for field in ['status','value_converged','support_required','support_certified']:
   np.testing.assert_array_equal(lc_flags[field],prior_flags[d['name']+'__'+pr+'__ordinary__'+field])
  for lib in libs:
   r=data[lib,d['name'],pr];a=np.load(P/'shards'/lib/(d['name']+'__'+pr+'.npz'))['values'][-1];valid=np.isfinite(a)&np.isfinite(ref);rel=abs(a[valid]-ref[valid])/np.maximum(abs(ref[valid]),1e-300)
   quality.append({'dataset':d['name'],'profile':pr,'library':lib,'n':len(a),'finite':int(np.isfinite(a).sum()),'median_relative_difference_to_lc':float(np.median(rel)),'p95_relative_difference_to_lc':float(np.quantile(rel,.95)),'max_relative_difference_to_lc':float(np.max(rel))})
summary={'measurement_complete':True,'conditions':len(data),'datasets':18,'epochs':info['total_epochs'],'physical_model':info['physical_model'],'rounds':9,'common_finite_datasets':common,'relative_time_to_lc':ratios,'times':times,'ld_cost':ldcost,'quality':quality,'prior_normal_api_values_bitwise_equal':True,'prior_normal_api_flags_equal':True,'lc_status':{pr:{field:sum(data['lcbinint',d['name'],pr][field] for d in info['datasets']) for field in ['value_converged','support_required','support_certified']} for pr in profiles},'scientific_accuracy_certified':False}
(P/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
with (P/'timings.tsv').open('w') as f:
 w=csv.writer(f,delimiter='\t',lineterminator='\n');w.writerow(['library','dataset','profile','ld','n','median_seconds','q25_seconds','q75_seconds','finite'])
 for (lib,n,pr),r in data.items():w.writerow([lib,n,pr,r['ld'],r['n'],r['median_seconds'],r['q25_seconds'],r['q75_seconds'],r['finite_last']])
fmt=lambda v:f"{v['median']:.3f} [{v['q25']:.3f}, {v['q75']:.3f}]"
lines=['# KB230598: 最適化後の通常APIと他4実装の比較','','## 結果','','軽量化した通常のnative LightCurveを基準に、各系列の9反復の時間中央値から時間比を求め、18系列を等重みで集約した。以下は系列間中央値 [第1四分位, 第3四分位]。相手の時間/lcbinint時間なので、1超ならlcbinintのほうが速い。合計時間・点数重みは使わない。IQRは信頼区間ではない。同一イベントの観測系列であり、18の独立イベントではない。','','| 実装 | LDなし | バンド別LDあり |','|---|---:|---:|']
for lib in libs:lines.append(f"| {lib} | {fmt(ratios[lib+'/uniform'])} | {fmt(ratios[lib+'/paper_ld'])} |")
lines+=['','## LD追加コスト','','同じ系列・同じ反復番号のLDあり時間/なし時間を9回で中央値にし、その系列間中央値とIQRを示す。','','| 実装 | LDあり/なし |','|---|---:|']
for lib in libs:lines.append(f'| {lib} | {fmt(ldcost[lib])} |')
lines+=['','## 数値の比較','','lcbinintに対する最大相対差。lcbinintを独立な真値とは扱わない。','','| 実装 | LDなし | LDあり |','|---|---:|---:|']
for lib in libs:
 cells=[]
 for pr in profiles:
  rows=[r for r in quality if r['library']==lib and r['profile']==pr];cells.append(f"{100*max(r['max_relative_difference_to_lc'] for r in rows):.5g}% ({sum(r['finite'] for r in rows)}/77843有限)")
 lines.append(f'| {lib} | {cells[0]} | {cells[1]} |')
lines+=['',f'全ライブラリ・全反復・両LDで有限だった共通系列は{len(common)}/18。lcbinintの値は直前の通常API比較の最終値と全系列・両LDでbitwise一致し、共通の状態フラグも完全一致した。','', '## 物理モデル・公開API・計時境界','','KB230598の実観測18系列・77,843時刻と既存の最良同時標本の静的7パラメータを使用。LOMと視差を両方外した。直前の通常API/JIT比較と同条件。以前の「LOMなし・視差あり」結果と混ぜない。再フィットはしておらず、この静的モデルがデータを同じ精度でfitするとは主張しない。','', 'lcbinintはLightCurve(times, params)のnative通常呼出しで、追加のJAX設定やwarmup計画は使わない。VBMとautodiff-vbmはBinaryLightCurve、MicroLUXはbinary_mag、MicroJAXはmag_binary(backend="cpu")に静的軌跡を合成する。全実装で静的軌跡と増光率を計時内に含める。MicroLUX/MicroJAXの角度規約はalpha+piへ変換し、32点ゲートで一致を確認した。','', '各系列全体を一括入力。padding/chunking/外側の時刻ループなし。モデル構築、入力準備、返却値の解析、I/Oは計時外。JAX実装はjit済み公開APIの返却値を同期してから時計を止める。初回呼出し・コンパイルを別記録し、warmup後の定常9反復を比較。LD有無の順を交互にする。パラメータを固定した定常呼出しであり、推論処理全体の速度主張ではない。','', 'CPU affinity 0、1 worker、OMP/BLAS1、float64、RSS 8GiB watchdog。指定できるAPIではatol=rtol=1e-3。MicroJAXの公開CPU規則には同じtol指定がない。LD係数はI=.5281、V/MOA-V=.70025、MOA-Red=.614175。','', '同じ要求tolでも達成精度が同じとは限らない。MicroLUXのLDは固定10円環で、LD精度をtolで保証しない。lcbinintの全域coverage認証も未実装。有限性・値の収束だけで独立精度やcoverageを認証しない。差の原因を今回新たに特定したという主張はしない。','', '## 来歴','','solver/APIコードは変更していない。最終通常APIのnativeは65fc31bb672373093ec4d880522ce4e021934223a3e6593e7351b4f2dfcbb308に固定。共有myenvのeditable importは別checkoutを指すため、測定ではsource/nativeを明示してimportした。共有環境は変更していない。','', 'inputs.json、common.py、worker.py、coordinator.py、gate.json、各shard/provenance.jsonに入力・import元・native/source hash・CPU・全反復時間を保存。各npzには全反復の値と観測時刻を保存。summary.json、timings.tsvは再計算なしにanalyze.pyから再生成できる。coordinatorは1 workerを順次起動し、条件ごとの完了ファイルで再開する。RSS/進捗を監視している。']
(P/'REPORT.md').write_text('\n'.join(lines)+'\n');(P/'validation.json').write_text(json.dumps({'conditions':180,'rounds':9,'all_epoch_arrays_exact':True,'prior_normal_api_values_bitwise_equal':True,'common_finite_datasets':len(common),'scientific_accuracy_certified':False},indent=2)+'\n');print('analyzed 180 conditions; common finite datasets',len(common),flush=True)
