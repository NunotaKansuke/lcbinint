from pathlib import Path
import json,hashlib,subprocess,shutil,difflib,statistics
import numpy as np
r=Path.cwd();e=r/'evidence/radial_band_handoff_20261020'
assert json.loads((e/'verified.json').read_text())['all_passed']
m=json.loads((e/'source.json').read_text())
assert all(hashlib.sha256((r/p).read_bytes()).hexdigest()==h for p,h in m['source_sha256'].items())
assert hashlib.sha256((r/'build-point-selector/_lcbinint.cpython-310-x86_64-linux-gnu.so').read_bytes()).hexdigest()==m['native_sha256']
assert all(hashlib.sha256((r/p).read_bytes()).hexdigest()==h for p,h in json.loads((e/'input-hashes.json').read_text()).items())
c=json.loads((e/'comparison2.json').read_text());a=json.loads((e/'accuracy-gate.json').read_text());g=json.loads((e/'changed-epoch-gradient.json').read_text());routing=json.loads((e/'routing-counts.json').read_text())
assert c['ready']['candidate']['native_sha256']==m['native_sha256']
assert c['ready']['baseline']['native_sha256']==m['baseline_native_sha256']
old=np.load(e/'baseline-phase2-values.npz');new=np.load(e/'candidate-phase2-values.npz');parity=[]
for key in old.files:
 assert np.isfinite(new[key]).all()
 parity.append({'key':key,'changed':int(np.count_nonzero(old[key]!=new[key])),'maximum_normalized_difference':float(np.max(abs(old[key]-new[key])/np.maximum(1.,abs(old[key]))))})
support_paths=['evidence/algebraic_lom_20261019/benchmark.py','evidence/orbital_cost_reduction_20261020/hardware_counters.py','evidence/default_api_route_audit_20261019/run_tests.py','evidence/orbital_cost_reduction_20261020/accuracy2-gate.json']
(e/'support-hashes.json').write_text(json.dumps({p:hashlib.sha256((r/p).read_bytes()).hexdigest() for p in support_paths},indent=2)+'\n')
(e/'parity.json').write_text(json.dumps(parity,indent=2)+'\n')
frequency=[]
for row in c['rows']:
 before=[s['baseline__kepler']['cycles']/s['baseline__kepler']['cpu_seconds']/1e9 for s in row['samples']]
 after=[s['candidate__kepler']['cycles']/s['candidate__kepler']['cpu_seconds']/1e9 for s in row['samples']]
 frequency.append({'profile':row['profile'],'kind':row['kind'],'GHz_before':before,'GHz_after':after,'paired_frequency_ratio':statistics.median(x/y for x,y in zip(before,after))})
(e/'frequency-diagnostics.json').write_text(json.dumps(frequency,indent=2)+'\n')
lo=json.loads((e/'baseline-likelihood.json').read_text());ln=json.loads((e/'candidate-likelihood.json').read_text());loss={}
for key in lo:
 og=np.asarray(lo[key]['gradient']);ng=np.asarray(ln[key]['gradient'])
 loss[key]={'value_difference':ln[key]['value']-lo[key]['value'],'maximum_normalized_gradient_difference':float(np.max(abs(ng-og)/np.maximum(1.,abs(og))))}
(e/'likelihood-parity.json').write_text(json.dumps(loss,indent=2)+'\n')
tests=next(line for line in reversed((e/'full-tests.log').read_text().splitlines()) if ' passed' in line)
branch=subprocess.check_output(['git','branch','--show-current'],text=True).strip();head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
value_reduction=[100*(1-1/x['cycle_speedup_before_to_candidate']['kepler']) for x in c['rows'] if x['kind']=='value']
gradient_reduction=[100*(1-1/x['cycle_speedup_before_to_candidate']['kepler']) for x in c['rows'] if x['kind']=='likelihood_reverse']
inverted=[x['profile']+'/'+x['kind'] for x in c['rows'] if x['cycle_speedup_before_to_candidate']['kepler']>1 and x['speedup_before_to_candidate']['kepler']<1]
wall_note='cycles削減と実時間倍率が逆向きの条件: '+', '.join(inverted) if inverted else '今回の全条件で実時間倍率も1を上回った'
lines=['# 根数の符号判定から直接半径帯を渡す','',f'branch `{branch}`, HEAD `{head}`。未コミット。既存のdirty changesは保持。','',
'## 結果','',
'角度四次式の根座標と画像seedを作らず、半径判別式の根なし区間と正確な不変量の符号から半径帯を作る経路を値・微分へ実装した。根分離の細分化は保証付き192-bit整数区間へ変更した。直接半径帯を先に使い、対称配置や不確定・未収束の場合は従来の192-node局所seed生成へ戻る。積分tolと勾配の有効性判定は変更していない。数学的な省略と拒否条件はDESIGN.md。','',
f'全体の大幅な高速化には届いていない。CPU cyclesでは値{min(value_reduction):.2f}–{max(value_reduction):.2f}%、scalar reverse{min(gradient_reduction):.2f}–{max(gradient_reduction):.2f}%の削減。実効クロック(cycles/CPU time)が変動し、{wall_note}。安定した実時間速度改善や普遍的な最速を主張しない。研究ブランチでの測定結果として保持する。','',
'## 通常API比較','',
'KB230598 77,843時刻、18データセット、視差+Kepler LOM、float64、atol=rtol=1e-3、CPU0・OMP/BLAS/MKL各1 thread。JAX compile/warmupとI/Oを除外して同期。5回の順序回転・反転したペア測定。scalar reverseはprofile fluxを含む尤度+14パラメータ勾配。','',
'倍率は各ペアの旧/新比の中央値。別々の秒中央値の商ではない。秒の中央値、cycles、instructions、全raw pairをJSONへ残す。','',
'| LD | 計算 | 旧 秒中央値 | 新 秒中央値 | 実時間ペア倍率 | cyclesペア倍率 | 新LOM/static cycles |','|---|---|---:|---:|---:|---:|---:|']
for row in c['rows']:
 lines.append(f"| {row['profile']} | {row['kind']} | {row['medians']['baseline__kepler']:.6f} | {row['medians']['candidate__kepler']:.6f} | {row['speedup_before_to_candidate']['kepler']:.4f} | {row['cycle_speedup_before_to_candidate']['kepler']:.4f} | {row['cycle_lom_overhead']['candidate']:.4f} |")
lines+=['','## 検証','',f"- C++ ctest通過。既知の因数分解可能な四次式による2/4/0根・未確定符号の回帰検査を追加。",f"- 正確な角度根列挙との対照: {(e/'plan-exact-gate-final.log').read_text().strip()}。拒否条件は従来経路へ戻し、受理条件だけを全体認証とはしない。",f"- 独立VBM円盤+適応LD円環参照 {sum(x['n'] for x in a['rows'])}条件。最大正規化差 {max(x['max_new_error'] for x in a['rows']):.6g}。tight tol=1e-9と参照の最大差 {max(x['max_tight_lc_error'] for x in a['rows']):.6g}。",f"- 変更Jacobian時刻の全LD和集合 {g['n']}時刻、4LD×14パラメータの3方向、step .01/.003/.001。tol=1e-3のADと値tol=1e-9の有限差分。best step誤差の最大 {max(min(s['relative_error'] for s in x['steps']) for x in g['rows']):.6g}、既定閾値2e-3以内。",f"- 全Python回帰/JAX: {tests}",f"- 固定幅整数の包含・根区間照合: {(e/'bounded-root-gate-final.log').read_text().strip()}。保存済み旧ソースを別実行ファイルにしても全333条件の根区間出力がbyte-identical。",f"- q変更時の尤度と14勾配: {json.loads((e/'qvariant-gate.json').read_text())['n']}条件で全出力有限。",'- 全77,843行の値収束、必要点のsupport flag、有効勾配を確認。support_certifiedはfalseのまま。HMC samplingやposteriorの検証は実施していない。','',
'## 不採用にした案','',
'粗い帯の中央を端点初期値にする案、正確な角度判別式の毎回計算、任意長版の直接半径帯による全面置換、任意長版での局所判定64-nodeへの短縮を試した。全体性能が悪化した案を既定へ残していない。各rejectedディレクトリへソース・ログ・比較結果を保存。固定幅化前の2.6%改善版はexact-plan-validated/へ検証済みソースとnativeを保存。189条件の限定診断での17–22%短縮を通常APIの速度として扱わない。','',
'## 再現','',
'source.json、input-hashes.json、compare.py/worker.py、validate.py、全raw comparisonを参照。--timing-onlyでC++/根数/速度、--checks-onlyで独立値/微分/全回帰の続きを実行できる。ソース・native・入力hashの同一性を検証。検証ファイルの退避でrouting.pyが一度欠けて停止したため、同一内容を復帰し、--finish-onlyで済んだ値/微分検査を確認して経路検査と全回帰を続行した。validation-checks.logとvalidation-finish.logに両方を残す。final-source/とfinal-native/を保存。this-task.patchは今回開始時点からの差分だけ。','',
'| orbit | LD | methods | converged | support flags | certified | valid gradients |','|---|---|---|---:|---:|---:|---:|']
for x in routing:lines.append(f"| {x['orbit']} | {x['profile']} | {x['methods']} | {x['value_converged']} | {x['seed_support_proven']} | {x['support_certified']} | {x['valid_gradient_entries']} |")
(e/'REPORT.md').write_text('\n'.join(lines)+'\n')
for directory in ['src','include','python']:
 shutil.copytree(r/directory,e/'final-source'/directory,ignore=shutil.ignore_patterns('__pycache__','*.pyc'),dirs_exist_ok=True)
for name in ['CMakeLists.txt','tests/unit/test_core.cpp','tests/regression/test_moving_caustic_geometry.py']:
 target=e/'final-source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(r/name,target)
for directory in ['lcbinint','lcbinint_jax']:
 shutil.copytree(r/'build-point-selector'/directory,e/'final-native'/directory,ignore=shutil.ignore_patterns('__pycache__','*.pyc'),dirs_exist_ok=True)
patch=[];names=list(json.loads((e/'before.json').read_text())['source'])+['src/lcbinint/magnification/algebraic_boundary/'+p for p in ['radial_support_plan.hpp','radial_support_plan_types.hpp','bounded_radial_roots.hpp']]
for name in names:
 before=e/'before-source'/name
 patch.extend(difflib.unified_diff(before.read_text().splitlines(True) if before.exists() else [],(r/name).read_text().splitlines(True),fromfile='before/'+name if before.exists() else '/dev/null',tofile='after/'+name))
(e/'this-task.patch').write_text(''.join(patch))
(e/'summary.json').write_text(json.dumps({'complete':True,'adopted_in_research_branch':True,'large_speedup_achieved':False,'stable_wall_speedup_established':False,'committed':False,'source':m,'tests':tests,'independent_cases':sum(x['n'] for x in a['rows']),'gradient_epochs':g['n'],'performance':[{k:v for k,v in x.items() if k!='samples'} for x in c['rows']]},indent=2)+'\n')
paths=[p for p in e.rglob('*') if p.is_file() and p!=e/'SHA256SUMS' and not p.name.startswith('cc') and 'cache' not in p.parts]
(e/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(e))+'\n' for p in sorted(paths)))
print('REPORT COMPLETE',flush=True)
