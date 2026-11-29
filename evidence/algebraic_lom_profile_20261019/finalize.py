from pathlib import Path
import json,hashlib,subprocess,difflib,re
r=Path.cwd();e=r/'evidence/algebraic_lom_profile_20261019';m=json.loads((e/'measurement.json').read_text());assert json.loads((e/'final-finished.json').read_text())['all_passed']
hashfile=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for p,h in m['hashes'].items():assert hashfile(r/p)==h,p
text=(e/'full-tests.log').read_text();assert '548 passed, 3 skipped' in text;assert '100% tests passed' in (e/'ctest-final.log').read_text()
old=json.loads((r/'evidence/algebraic_lom_20261019/benchmark.json').read_text());oldnative=json.loads((r/'evidence/algebraic_lom_20261019/after-group-benchmark.json').read_text())
rows=[]
for item in m['rows']:
 if item['orbit']!='kepler':continue
 profile=item['profile'];static=next(x for x in m['rows'] if x['orbit']=='static' and x['profile']==profile)
 previous=next(x for x in old['joint_likelihood'] if x['profile']==profile);previous_native=next(x for x in oldnative['rows'] if x['profile']==profile)
 row={'profile':profile,'value':item['native_value']['median_seconds'],'jacobian':item['native_full_jacobian']['median_seconds'],'reverse':item['likelihood_reverse']['median_seconds'],'static_value':static['native_value']['median_seconds'],'static_reverse':static['likelihood_reverse']['median_seconds'],'value_speedup':previous_native['value']['median_seconds']/item['native_value']['median_seconds'],'reverse_speedup':previous['jax_reverse_value_gradient']['median_seconds']/item['likelihood_reverse']['median_seconds'],'value_lom_ratio':item['native_value']['median_seconds']/static['native_value']['median_seconds'],'reverse_lom_ratio':item['likelihood_reverse']['median_seconds']/static['likelihood_reverse']['median_seconds'],'parity':item['parity']};rows.append(row)
gate=json.loads((e/'gradient-gate.json').read_text());worst=max(step['relative_error'] for row in gate['rows'] for step in row['steps'])
summary={'rows':rows,'worst_directional_fd_relative':worst,'target_lom_ratio':2.,'target_met':all(x['value_lom_ratio']<=2 and x['reverse_lom_ratio']<=2 for x in rows),'tests':'548 passed, 3 skipped','cpp':'1/1 passed','committed':False}
(e/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
sourcepaths=subprocess.check_output(['git','diff','--name-only'],text=True).splitlines();sourcepaths=[p for p in sourcepaths if not p.startswith('evidence/')]
sourcepaths+=['tests/regression/test_algebraic_boundary_orbit.py','tests/data/algebraic_boundary/orbit_ld_reference.json']
inputs=[r/'evidence/kb230598_api_comparison_20261018/inputs.json',r/'evidence/kb230598_api_comparison_20261018/epochs.npz',r/'evidence/kb230598_hmc_gradient_20261019/photometry.npz']
provenance={'head':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'branch':subprocess.check_output(['git','branch','--show-current'],text=True).strip(),'host':subprocess.check_output(['hostname'],text=True).strip(),'sources':{p:hashfile(r/p) for p in sourcepaths},'inputs':{str(p.relative_to(r)):hashfile(p) for p in inputs},'measurement':m['hashes'],'baseline_report':'evidence/algebraic_lom_20261019/REPORT.md','master_review':'main-review.md'}
(e/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
patch=''
for before,after in [('before-finite.cpp','src/lcbinint/magnification/finite_source_magnifier.cpp'),('before-test.cpp','tests/unit/test_core.cpp')]:
 patch+=''.join(difflib.unified_diff((e/before).read_text().splitlines(True),(r/after).read_text().splitlines(True),fromfile='a/'+after,tofile='b/'+after))
(e/'optimization.patch').write_text(patch)
full_patch=subprocess.check_output(['git','diff','--',*sourcepaths],text=True)
for name in sourcepaths:
    tracked=subprocess.run(['git','ls-files','--error-unmatch',name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0
    if not tracked:
        full_patch+=''.join(difflib.unified_diff([], (r/name).read_text().splitlines(True),fromfile='/dev/null',tofile='b/'+name))
(e/'source.patch').write_text(full_patch)
report='''# LOM の詳細コースティク再構築の最適化

77,843観測時刻、18系列、float64、atol=rtol=1e-3、CPU0、OMP/BLAS 1スレッド。LDありは観測バンドの3係数でまとめて評価。モデル作成・I/O・コンパイル・ウォームアップを除外し、JAXの完了を待って計時。値7回、全ヤコビアン3回、尤度と逆モード7回の中央値。

| 条件 | LOMなし 値 [s] | LOMあり 値 [s] | LOMなし 尤度+勾配 [s] | LOMあり 尤度+勾配 [s] | 値のLOM倍率 | 勾配のLOM倍率 |
|---|---:|---:|---:|---:|---:|---:|
'''
for x in rows:report+=f"| {x['profile']} | {x['static_value']:.4f} | {x['value']:.4f} | {x['static_reverse']:.4f} | {x['reverse']:.4f} | {x['value_lom_ratio']:.2f} | {x['reverse_lom_ratio']:.2f} |\n"
report+='\n**LOMの影響を2倍以内にする目標は未達。** 値だけと、全14物理パラメータを使うスカラー尤度+逆モードを区別する。尤度は各系列のfs/fbを解析的に求めるGaussian profile loss。HMC実走行や最良フィットの承認ではない。静的モデルとKeplerモデルでは光度曲線自体も変わるため、この倍率はこのイベントの全APIワークロード比較であり、純粋な軌道演算だけの倍率ではない。\n\n'
for x in rows:report+=f"- {x['profile']}: 前回から値 {x['value_speedup']:.3f}倍、尤度+勾配 {x['reverse_speedup']:.3f}倍の高速化。全時刻×14列ヤコビアン {x['jacobian']:.4f}s。\n"
report+='''
変更は、詳細形状の四次方程式の根を間隔の解析的3次式で予測し、各時刻の残差と全根からの多項式再構成を検証すること。失敗時はNewton補正・元の根ソルバへ戻す。共役対称性で半位相だけを解き、枝対応は各行の最近点が重複しない場合だけ厳密な最小コスト解を短絡する。空間索引のバッファも再利用する。1400位相の設定値や積分の許容誤差は減らしていない。通常APIと微分APIの共有カーネルに適用。

初期のモデル直呼び診断は通常APIと幾何が一致しないため、値や正確なコスト帰属の根拠に使わない。`geometry.txt` は通常APIの `finite_source_geometry` から作成し、`geometry-profile.txt` はその入力を使った中間候補の内部計時。根の計算、レンズ写像、空間索引のコストを分離した。現在の速度の根拠は `measurement.json`。

一律512区間の包囲は0.97sに悪化し不採用。必要時だけ512区間にする診断コピーは、同じ幾何のC++直呼びで約0.53s対約0.58sだったが、本体へは入れていない。追加した粗い包囲照会もキャッシュ更新を増やすため取り除いた。試行コードはevidence内に残している。

masterの `8e4a63e6` を確認した。source-scale mesh + full-mesh retry の方針は参考にしたが、今回のrhoでは1400から約1121への削減に留まり、本体には移植していない。親チェックアウトの別開発枝の種キャッシュ索引・参照共有も確認した。参照元の詳細は `main-review.md`。

検証:

- C++ 1/1、Python全回帰 548 passed / 3 skipped。
- 奇数・偶数位相、相反質量比、近接/広域/トポロジー境界を含む独立四次方程式との全根比較を追加。
'''
for x in rows:
 report+=f"- {x['profile']}: 前回の全時刻の値との最大相対差 {max(p['max_value_relative'] for p in x['parity']):.4g}、全ヤコビアンの最大スケール付き差 {max(p['max_gradient_scaled'] for p in x['parity']):.4g}（分母 max(abs(前回値),1e-8)）。\n"
report+=f"- 実データ16時刻、LD有無、3方向×3差分幅の最悪方向微分差 {worst:.4g}。これは全時刻の微分精度やHMC適性の認証ではない。\n\n未コミット。共有インストールは更新していない。残る主要課題は、近傍の時刻で詳細コースティク全体を再評価する回数そのものを減らすこと。\n"
(e/'REPORT.md').write_text(report)
files=[p for p in e.iterdir() if p.is_file() and p.suffix in {'.py','.json','.md','.patch','.log','.txt','.cpp','.npz','.npy'} and p.name not in {'SHA256SUMS','finalize.log'}]
(e/'SHA256SUMS').write_text(''.join(f'{hashfile(p)}  {p.name}\n' for p in sorted(files)))
print(json.dumps(summary,indent=2))
