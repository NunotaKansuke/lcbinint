from pathlib import Path
import json,hashlib,subprocess,shutil,difflib,statistics
r=Path.cwd();e=r/'evidence/radial_support_20261020'
assert json.loads((e/'verified.json').read_text())['all_passed']
m=json.loads((e/'source.json').read_text());assert all(hashlib.sha256((r/p).read_bytes()).hexdigest()==h for p,h in m['source_sha256'].items())
assert hashlib.sha256((r/'build-point-selector/_lcbinint.cpython-310-x86_64-linux-gnu.so').read_bytes()).hexdigest()==m['native_sha256']
subprocess.run(['git','diff','--check'],check=True)
c=json.loads((e/'comparison2.json').read_text());a=json.loads((e/'accuracy-gate.json').read_text());g=json.loads((e/'changed-epoch-gradient.json').read_text());routing=json.loads((e/'routing-counts.json').read_text());tests=(e/'full-tests.log').read_text().splitlines()[-1]
assert c['ready']['candidate']['native_sha256']==m['native_sha256'];assert c['ready']['baseline']['native_sha256']==m['baseline_native_sha256']
frequency=[]
for row in c['rows']:
 samples=row['samples']
 before=[x['baseline__kepler']['cycles']/x['baseline__kepler']['cpu_seconds']/1e9 for x in samples]
 after=[x['candidate__kepler']['cycles']/x['candidate__kepler']['cpu_seconds']/1e9 for x in samples]
 frequency.append({'profile':row['profile'],'kind':row['kind'],'paired_effective_frequency_ratio':statistics.median(x/y for x,y in zip(before,after)),'GHz_before':before,'GHz_after':after})
(e/'frequency-diagnostics.json').write_text(json.dumps({'native_sha256':m['native_sha256'],'rows':frequency},indent=2)+'\n')
import numpy as np
old=np.load(e/'baseline-phase2-values.npz');new=np.load(e/'candidate-phase2-values.npz');parity=[]
for key in old.files:
 assert np.isfinite(new[key]).all()
 parity.append({'key':key,'changed':int(np.count_nonzero(old[key]!=new[key])),'maximum_normalized_difference':float(np.max(abs(old[key]-new[key])/np.maximum(1.,abs(old[key]))))})
(e/'parity.json').write_text(json.dumps(parity,indent=2)+'\n')
loss_old=json.loads((e/'baseline-likelihood.json').read_text());loss_new=json.loads((e/'candidate-likelihood.json').read_text());loss_diff={}
for key in loss_old:
 old_gradient=np.asarray(loss_old[key]['gradient']);new_gradient=np.asarray(loss_new[key]['gradient'])
 delta=float(np.max(abs(new_gradient-old_gradient)/np.maximum(1.,abs(old_gradient))))
 loss_diff[key]={'value_difference':loss_new[key]['value']-loss_old[key]['value'],'maximum_normalized_gradient_difference':delta}
(e/'likelihood-parity.json').write_text(json.dumps(loss_diff,indent=2)+'\n')
branch=subprocess.check_output(['git','branch','--show-current'],text=True).strip();head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
lines=['# 像の支持帯を直接分離する seed 生成','',f'ブランチ `{branch}`、HEAD `{head}`。未コミット。既存の変更は保持。','', '## 結論','', '全コースティックを作る前に、像の支持領域を半径14次・角度4次の実多項式から直接列挙する経路を実装した。入力doubleを正確な二進有理数として読み、整数 Bernstein の符号変化で根のない隙間を見つける。高精度の全複素根を求める必要も、critical curveを描く必要もない。数学的根拠はDESIGN.md。','', '前回の安い局所探索を先に使い、その未解決条件に新方式を接続した。新方式も拒否した場合だけ従来の全体 geometry へ戻る。値と微分の共通入口で使い、point/hex・積分の許容誤差と勾配有効性の閾値は変更していない。','', '同じ77,843行の保存native geometry・同じ順番の診断で、全コースティック構築は前回72回から今回0回。前々回は189回だった。この診断の順番は通常LightCurve APIと同一とは限らず、APIの時間内訳と同一視しない。','', '## 通常APIの速度','', 'KB230598実データ77,843時刻・18データセット、視差+Kepler LOM、float64、atol=rtol=1e-3、CPU0、1スレッド。直前の最速版81b26297を基準に、5回の順序回転・反転したペア測定。JAXコンパイル・warmup・I/Oを除き同期する。scalar reverseは尤度+14物理パラメータ勾配。q変更の評価点も測定する。','', '| LD | 計算 | 新版秒中央値 | 実時間ペア速度比 | cyclesペア速度比 | 新LOM/static cycles |','|---|---|---:|---:|---:|---:|']
for row in c['rows']:lines.append(f"| {row['profile']} | {row['kind']} | {row['medians']['candidate__kepler']:.6f} | {row['speedup_before_to_candidate']['kepler']:.4f} | {row['cycle_speedup_before_to_candidate']['kepler']:.4f} | {row['cycle_lom_overhead']['candidate']:.4f} |")
values=[row for row in c['rows'] if row['kind']=='value']
gradients=[row for row in c['rows'] if row['kind']=='likelihood_reverse']
value_reduction=[100*(1-1/row['cycle_speedup_before_to_candidate']['kepler']) for row in values]
gradient_reduction=[100*(1-1/row['cycle_speedup_before_to_candidate']['kepler']) for row in gradients]
lines+=['',f"CPU cyclesの削減は値 {min(value_reduction):.2f}〜{max(value_reduction):.2f}%、逆勾配 {min(gradient_reduction):.2f}〜{max(gradient_reduction):.2f}%。全体構築をなくしても整数分離等の費用は残り、桁違いの高速化には達していない。",f"新版のLOM/static cycles比は値 {values[0]['cycle_lom_overhead']['candidate']:.3f}/{values[1]['cycle_lom_overhead']['candidate']:.3f}、逆勾配 {gradients[0]['cycle_lom_overhead']['candidate']:.3f}/{gradients[1]['cycle_lom_overhead']['candidate']:.3f}（LDなし/あり）。勾配の2倍以下という目標は未達。"]
lines+=['','速度比は各ペアの旧/新比の中央値で、別々の秒中央値の商ではない。CPU周波数の変動があるので、秒とcyclesを併記し、小さい実時間差を普遍的な改善とは扱わない。外部手法の速度比較やHMCサンプラーの収束評価はこのタスクでは行っていない。','', '## 検証','', '- 角度の既知実根・複素根・端点根・重根・零多項式のC++回帰検査に合格。','- 境界4次式と半径14次式の判別式恒等式を108組で正確な整数演算により照合し、差が厳密に零。',f"- 最終版の189条件seed診断: {(e/'seed-final.log').read_text().splitlines()[-1]}",f'- 全Python回帰/JAX検査: {tests}',f"- 独立VBMの円盤/LD円環積分{sum(row['n'] for row in a['rows'])}条件。最大正規化誤差 {max(row['max_new_error'] for row in a['rows']):.6g}。tight値(tol=1e-9)と独立参照の最大差 {max(row['max_tight_lc_error'] for row in a['rows']):.6g}。",f"- 各LD帯域でJacobianが変わった全{g['n']}時刻の和集合について、14パラメータの3方向×4LD条件を有限差分step sweepで検査。最良相対誤差の最大 {max(min(step['relative_error'] for step in row['steps']) for row in g['rows']):.6g}、既定の2e-3以内。勾配tol=1e-3、有限差分の値tol=1e-9。",f"- 全時刻の新旧最大正規化差: 値 {max(row['maximum_normalized_difference'] for row in parity if row['key'].endswith('__mu')):.6g}、Jacobian {max(row['maximum_normalized_difference'] for row in parity if row['key'].endswith('__jacobian')):.6g}。全出力有限。",'- 通常APIの全時刻の値収束、積分点のseed_support_proven、勾配有効性を確認。support_certifiedは全点falseのまま。整数根分離の正確さ、浮動小数witnessの受理、積分器全体の全像認証は区別する。','', '## 残した試作と限界','', '- 既存の浮動小数Sturm経路は保存189条件すべてでChainPivotUncertain。整数Bernsteinでは分離できたが、これだけを速度比較とは扱わない。','- 512/1024/2048bitのinline storageを比較。512を採用したが、整数自体は可変長であり固定精度によるoverflow受理はしない。','- 近似根を案内として正確なsign-changeとDescartes上界で検証する案は、seed単体の時間を改善せず不採用。prototypeとログは保存。','- 最終レビューで近極の座標丸め増幅をguardへ加えた。前段測定はpre-witness-bound/へ保存し、最終版を再ビルドして速度/精度/微分/回帰を再実行した。','- ゼロ係数の追加退化ケースで負のshift例外を再現し、ゼロの乗算結果を正規化する修正と回帰検査を追加。修正前の全結果はpre-zero-normalization/へ保存し、修正版で測定・独立照合・微分・全回帰検査を再実行した。','- 近接根の分離不能、表現不能な隙間、零多項式、予算切れ、近極witness等は従来経路へ戻る。任意のイベントで全体構築が零とは主張しない。','', '## 再現','', 'source.jsonが測定/検証したsource/nativeのハッシュ。compare.py/worker.pyが通常APIの速度、validate.pyが全検査、prepare_coverage.pyが微分時刻の和集合。final-source/とfinal-native/を保存。this-task.patchは今回開始時点からの差分で、既存のdirty changesを分離。SHA256SUMSを添付。','', '| orbit | LD | methods | converged | seed flags | certified | valid gradients |','|---|---|---|---:|---:|---:|---:|']
for row in routing:lines.append(f"| {row['orbit']} | {row['profile']} | {row['methods']} | {row['value_converged']} | {row['seed_support_proven']} | {row['support_certified']} | {row['valid_gradient_entries']} |")
(e/'REPORT.md').write_text('\n'.join(lines)+'\n')
for directory in ['src','python']:shutil.copytree(r/directory,e/'final-source'/directory,ignore=shutil.ignore_patterns('__pycache__','*.pyc'),dirs_exist_ok=True)
for path in ['CMakeLists.txt','tests/unit/test_core.cpp','tests/regression/test_moving_caustic_geometry.py']:
 target=e/'final-source'/path;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(r/path,target)
for directory in ['lcbinint','lcbinint_jax']:shutil.copytree(r/'build-point-selector'/directory,e/'final-native'/directory,ignore=shutil.ignore_patterns('__pycache__','*.pyc'),dirs_exist_ok=True)
patch=[]
for name,old_file in [('src/lcbinint/magnification/algebraic_boundary/seeded_radial_frontier_value.hpp','before-seeded_radial_frontier_value.hpp'),('tests/unit/test_core.cpp','before-test_core.cpp')]:patch.extend(difflib.unified_diff((e/old_file).read_text().splitlines(True),(r/name).read_text().splitlines(True),fromfile='before/'+name,tofile='after/'+name))
for name in ['exact_radial_support.hpp','radial_support_seeds.hpp']:
 path='src/lcbinint/magnification/algebraic_boundary/'+name;patch.extend(difflib.unified_diff([],(r/path).read_text().splitlines(True),fromfile='/dev/null',tofile='after/'+path))
(e/'this-task.patch').write_text(''.join(patch))
(e/'summary.json').write_text(json.dumps({'complete':True,'adopted_in_research_branch':True,'committed':False,'source':m,'full_caustic_builds_before':72,'full_caustic_builds_after':0,'independent_cases':sum(row['n'] for row in a['rows']),'gradient_epochs':g['n'],'tests':tests,'performance':[{k:v for k,v in row.items() if k!='samples'} for row in c['rows']]},indent=2)+'\n')
paths=[p for p in e.rglob('*') if p.is_file() and p.name!='SHA256SUMS' and not p.name.startswith('cc') and 'cache' not in p.parts]
(e/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(e))+'\n' for p in sorted(paths)))
print('REPORT COMPLETE',flush=True)
