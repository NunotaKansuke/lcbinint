from pathlib import Path
import json,hashlib,shutil,subprocess,difflib,platform
r=Path.cwd();e=r/'evidence/local_caustic_seeds_20261020';old=r/'evidence/orbital_cost_reduction_20261020'
assert json.loads((e/'finished.json').read_text())['all_passed']
assert json.loads((e/'supplement-accuracy.json').read_text())['passed']
assert json.loads((e/'changed-epoch-gradient.json').read_text())['passed']
manifest=json.loads((e/'validation-source.json').read_text())
for f,h in manifest.items():assert hashlib.sha256((r/f).read_bytes()).hexdigest()==h,f
for f in manifest:
 if f.startswith('build-point-selector/'):continue
 p=e/'final-source'/f;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(r/f,p)
for name in ['lcbinint','lcbinint_jax']:shutil.copytree(r/'build-point-selector'/name,e/'final-native'/name,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
patch=[]
for f in manifest:
 if f.startswith('build-point-selector/'):continue
 before=old/'final-source'/f
 patch.extend(difflib.unified_diff(before.read_text().splitlines(True) if before.exists() else [],(r/f).read_text().splitlines(True),fromfile='before/'+f,tofile='after/'+f))
(e/'final-vs-before.patch').write_text(''.join(patch))
(e/'source.patch').write_bytes(subprocess.check_output(['git','diff','--','src','include','tests','docs']))
provenance={'host':platform.node(),'head':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'branch':subprocess.check_output(['git','branch','--show-current'],text=True).strip(),'repository':str(r),'status':subprocess.check_output(['git','status','--short'],text=True),'native_sha256':manifest[next(k for k in manifest if k.startswith('build-point-selector/'))],'inputs':{f:hashlib.sha256((r/f).read_bytes()).hexdigest() for f in ['evidence/algebraic_lom_20261019/benchmark.py','evidence/kb230598_api_comparison_20261018/inputs.json','evidence/kb230598_api_comparison_20261018/epochs.npz','evidence/kb230598_hmc_gradient_20261019/photometry.npz']},'scope':'77843 observed epochs, 18 datasets; CPU0, float64, atol=rtol=1e-3; 5 rotated paired repetitions; warmup and compilation excluded; synchronized reverse-mode scalar likelihood; one worker active at a time'}
(e/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
d=json.loads((e/'comparison2.json').read_text());accuracy=json.loads((e/'supplement-accuracy.json').read_text())
lines=['# LOM経路の局所seed試作と再試行削減','',f"ブランチ `{provenance['branch']}`、HEAD `{provenance['head']}`。今回の変更は未コミット。",'', '## 結論','', '採用した変更は、連続包囲に失敗した区間での無条件の根再計算を省くことだけ。係数誤差が支配する場合のNewton／cold再試行、Rouche包囲条件、区間分割、証明不能時の積分fallbackは残した。許容誤差は変更していない。安全証明が少し慎重になり、積分点数はLOM一様416→424、LD411→415となるが、再試行を省いた分だけ総計算量は減った。','', '値の実時間ペア速度比はLDなし1.036倍、LDあり1.037倍。逆モードはユーザー空間CPU cyclesで約1.7%削減したが、実時間の明確な改善は確認できない。LOMなし比2倍以下は未達。大幅高速化や別イベントでの普遍的な改善とは扱わない。','', '## 通常APIの比較','', '実データ77,843点・18データセット。視差＋Kepler LOM。各帯域のLD係数0.5281/0.614175/0.70025を使用。CPU0、1スレッド、float64、atol=rtol=1e-3。5回の交互・順序回転測定。JAXコンパイル・warmup・I/Oを除外し完了を同期。比較前後のnativeハッシュはcomparison2.jsonに記録。速度比は各ペアの比の中央値であり、別々の秒数中央値の商ではない。CPU周波数が変動するため秒数とcyclesを併記する。','', '| LD | 計算 | 旧秒中央値 | 新秒中央値 | 実時間ペア速度比 | cyclesペア速度比 | 新LOM/static cycles |','|---|---|---:|---:|---:|---:|---:|']
for z in d['rows']:
 kind={'value':'値','likelihood_reverse':'尤度＋14勾配','changing_q':'q変更時の尤度＋14勾配'}[z['kind']]
 lines.append(f"| {z['profile']} | {kind} | {z['medians']['baseline__kepler']:.6f} | {z['medians']['candidate__kepler']:.6f} | {z['speedup_before_to_candidate']['kepler']:.4f} | {z['cycle_speedup_before_to_candidate']['kepler']:.4f} | {z['cycle_lom_overhead']['candidate']:.4f} |")
lines+=['','## 不採用の試作','','1. 包囲を追加計算して光源近傍の位相だけを残す局所seed案。LOM値計算のcyclesコストが約27〜33%増えたため撤回した。','2. 既存包囲だけを再利用する局所seed案。約2%の遅延が残り撤回した。','3. 粗い包囲の早期拒否条件のみの変更。微小なs変化で余分に積分へ回る17点は解消しなかったため撤回した。','','試作コードと全測定をtree-expensive.hpp、finite-local.cpp、reuse-source/、expensive-trial/、reuse-trial/へ保存。通常経路には局所seed処理を残していない。','','## 17点の判定調査','','同じ静的な光源位置でsだけ±1e-12変えるとhexから積分へ17点増える。密な65,536位相で四次方程式を解いた最近傍サンプル距離は3.008〜4.605 rhoだった。ただしサンプル距離は真の距離の上界であり連続証明ではない。連続包囲は1回の包囲更新予算128または深さ12で止まった。予算を単に増やす方針は、積分より高くつく可能性があり採用していない。route-before.csv、clearance-repeat.log、dense-distance.logに詳細を保存。','','## 検証','', '- C++ unit_core合格。動的コースティクと軌道の焦点テスト36 passed。全Python検査554 passed / 3 skipped（408.34秒）。full-tests.logを参照。','- 値の差は全曲線で一様8点・LD Iの4点のみ。最大正規化差6.546e-10、Jacobian最大正規化差3.547e-6。その他はビット一致。','- 独立VBM一様円盤とLD円環積分で、前回の難しい条件と今回ビット差がある全点を再照合。','- 通常の実測光度尤度の方向有限差分と、変更があった全8時刻での合成Gaussian scalar objectiveの14パラメータ方向有限差分を検査。後者は本番tol=1e-3の逆微分をtol=1e-9の値の有限差分と比較し、既定の相対基準2e-3を維持。','']
for z in accuracy['rows']:lines.append(f"- 独立照合 {z['profile']} LD={z['limb']}: {z['n']}条件、最大正規化誤差{z['max_new_error']:.6g}、tight計算{z['max_tight_lc_error']:.6g}。")
lines+=['','全曲線のvalue_convergedは全点true、積分点のseed_support_provenもtrueだが、support_certifiedは引き続き全点false。有限値・収束と全像supportの数学的認証は区別する。','','## 再現','','compare.py/worker.pyが通常API比較。validate.pyが経路件数、C++、焦点テスト、初期独立照合、有限差分、全Python検査を順に実行。追加照合はsupplement_accuracy.pyとchanged_epoch_gradient.py。final-vs-before.patchが今回だけの差分、source.patchは追跡済みファイルのブランチ差分。final-source/、final-native/、validation-source.jsonに検証したソース・nativeを保存。外部ライブラリとの速度比較は今回は再実行していない。','']
(e/'REPORT.md').write_text('\n'.join(lines))
files=[p for p in e.rglob('*') if p.is_file() and 'tmp' not in p.relative_to(e).parts and p.name!='SHA256SUMS']
(e/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(e))+'\n' for p in sorted(files)))
print('FINALIZED',len(files))
