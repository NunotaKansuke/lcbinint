from pathlib import Path
import json,hashlib,subprocess,re,platform,importlib.metadata
import numpy as np
r=Path.cwd();e=r/'evidence/algebraic_lom_20261019'
assert json.loads((e/'ordered-finished.json').read_text())['all_stages_passed']
a=json.loads((e/'before-disks-benchmark.json').read_text());b=json.loads((e/'benchmark.json').read_text())
rows={}
for profile in ['uniform','paper_ld']:
 old={v['dataset']:v for v in a['rows'] if v['profile']==profile};new={v['dataset']:v for v in b['rows'] if v['profile']==profile}
 ratios=[old[k]['native_value']['median_seconds']/new[k]['native_value']['median_seconds'] for k in old]
 rows[profile]={'series_value_median_ms':float(np.median([x['native_value']['median_seconds']*1000 for x in new.values()])), 'series_full_jacobian_median_ms':float(np.median([x['native_full_jacobian']['median_seconds']*1000 for x in new.values()])), 'before_series_value_median_ms':float(np.median([x['native_value']['median_seconds']*1000 for x in old.values()])), 'value_speed_ratio_median':float(np.median(ratios)), 'value_speed_ratio_iqr':np.quantile(ratios,[.25,.75]).tolist(),'n':sum(x['n'] for x in new.values()),'integrated':sum(x['integrated'] for x in new.values()),'values_converged':sum(x['values_converged'] for x in new.values()),'gradient_valid':sum(x['gradient_valid'] for x in new.values()),'coverage_certified':sum(x['coverage_certified'] for x in new.values())}
 oldloss=next(x for x in a['joint_likelihood'] if x['profile']==profile);newloss=next(x for x in b['joint_likelihood'] if x['profile']==profile)
 rows[profile].update(hmc_reverse_seconds=newloss['jax_reverse_value_gradient']['median_seconds'],before_hmc_reverse_seconds=oldloss['jax_reverse_value_gradient']['median_seconds'],hmc_speed_ratio=oldloss['jax_reverse_value_gradient']['median_seconds']/newloss['jax_reverse_value_gradient']['median_seconds'],loss_difference=newloss['loss']-oldloss['loss'],gradient_difference=(np.asarray(newloss['gradient'])-oldloss['gradient']).tolist())
before=np.load(e/'before-disks-parity.npz');after=np.load(e/'after-disks-parity.npz');parity=[]
for key in before.files:
 x,y=before[key],after[key]
 if x.dtype==bool:
  parity.append({'key':key,'mismatches':int(np.count_nonzero(x!=y))})
 else:
  assert np.isfinite(y).all();np.testing.assert_allclose(x,y,atol=2e-3,rtol=2e-3)
  parity.append({'key':key,'exact':bool(np.array_equal(x,y)),'max_relative_difference':float(np.max(np.abs(x-y)/np.maximum(np.abs(x),1e-300)))})
flags_exact=all(x.get('mismatches',0)==0 for x in parity);values_exact=all(x.get('exact',True) for x in parity)
group_before=json.loads((e/'before-group-benchmark.json').read_text())
group_after=json.loads((e/'after-group-benchmark.json').read_text())
group_rows=[]
for old,new in zip(group_before['rows'],group_after['rows']):
 group_rows.append({'profile':new['profile'],'value_seconds':new['value']['median_seconds'],
  'full_jacobian_seconds':new['full_jacobian']['median_seconds'],
  'value_speed_ratio':old['value']['median_seconds']/new['value']['median_seconds'],
  'full_jacobian_speed_ratio':old['full_jacobian']['median_seconds']/new['full_jacobian']['median_seconds']})
group_a=np.load(e/'before-group-values.npz');group_b=np.load(e/'after-group-values.npz');group_parity=[]
for key in group_a.files:
 x,y=group_a[key],group_b[key];assert np.isfinite(y).all()
 np.testing.assert_allclose(x,y,rtol=2e-3,atol=2e-3)
 group_parity.append({'key':key,'exact':bool(np.array_equal(x,y)),'max_relative_difference':float(np.max(abs(x-y)/np.maximum(abs(x),1e-8)))})

gate=json.loads((e/'gradient-gate.json').read_text());max_fd=min_fd=0.
max_fd=max(s['relative_error'] for row in gate['rows'] for s in row['steps'])
tests=(e/'full-tests-accepted.log').read_text();test_result=re.findall(r'\d+ passed[^\n]*',tests)[-1]
assert not re.search(r'(^|\s)\d+ failed', tests)
assert not re.search(r'^FAILED ', tests, re.M)
modified=subprocess.check_output(['git','diff','--name-only'],text=True).splitlines();scope=[p for p in modified if not p.startswith('evidence/')]+['tests/regression/test_algebraic_boundary_orbit.py','tests/data/algebraic_boundary/orbit_ld_reference.json']
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
hashes={p:digest(r/p) for p in scope}
for p in scope:
 if p.startswith(('python/lcbinint/','python/lcbinint_jax/')):
  copy=r/'build-point-selector'/Path(p).relative_to('python');assert digest(copy)==hashes[p],p
native=next((r/'build-point-selector/lcbinint').glob('_lcbinint*.so'));assert digest(native)==b['native_sha256']
assert a['params']==b['params'] and a['tolerances']==b['tolerances']
assert digest(next((e/'before-disks-package/lcbinint').glob('_lcbinint*.so')))==a['native_sha256']==group_before['native_sha256']
assert group_after['native_sha256']==b['native_sha256']
input_paths=['evidence/kb230598_api_comparison_20261018/inputs.json','evidence/kb230598_api_comparison_20261018/epochs.npz','evidence/kb230598_hmc_gradient_20261019/photometry.npz']
provenance={'input_sha256':{p:digest(r/p) for p in input_paths},'head':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'branch':subprocess.check_output(['git','branch','--show-current'],text=True).strip(),'host':platform.node(),'native':str(native),'native_sha256':digest(native),'source_sha256':hashes,'installed_VBMicrolensing_version':importlib.metadata.version('VBMicrolensing'),'jax_version':importlib.metadata.version('jax'),'benchmark_params':b['params'],'test_result':test_result,'shared_installation_changed':False,'committed':False}
(e/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
patch=subprocess.check_output(['git','diff','--',*[p for p in scope if p in modified]])
for p in scope:
 if p not in modified:
  diff=subprocess.run(['git','diff','--no-index','--','/dev/null',p],stdout=subprocess.PIPE)
  assert diff.returncode in (0,1)
  patch+=diff.stdout
(e/'source.patch').write_bytes(patch)
summary={'grouped_native':group_rows,'grouped_parity':group_parity,'profiles':rows,'vector_separation':b['vector_separation'],'values_exact':values_exact,'flags_exact':flags_exact,'parity':parity,'worst_directional_fd_relative_error':max_fd,'test_result':test_result,'native_sha256':digest(native)}
(e/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
report=['# LOMのalgebraic経路接続と最適化','', '円軌道・Kepler軌道を通常のLightCurve APIと一次微分経路へ接続した。視差併用にも対応する。single-source binaryでxallarapがない場合はデフォルトで選択される。共有環境のインストールは更新せず、実験ブランチとbuild-point-selectorで検証した。','', '## 実装','', '- 通常値: 既存の時刻別軌道・光源座標をC++ルーターへ一括入力。','- 通常with_gradient: 融合積分で得る局所5微分に、キャッシュした軌道・座標変換のJacobianを掛ける。積分の再実行なし。静的7列に追加の入力パラメータ列が続く。float64のJAXが必要。','- HMC向け: scalarまたは時刻別ベクトルsを受けるCPU FFIとcustom JVPを通し、外側のスカラー尤度を逆モードで微分。','- Kepler軌道の時刻不変な幾何を完全一致キーで再利用。thread-local cacheで並列呼出しを分離。1,000条件で変更前とbitwise一致、軌道のみの測定はorbit-timing.json。','- causticの解析strip・全体半径、sの区間全体を含むRouché包絡を使用。確認できた区間内だけ連続包絡と距離証拠を再利用する。区間の証明が失敗すると、その評価では厳密な時刻別構築に戻る。通常nativeは順不同時刻を時刻順、FFIは時刻別sをs順に評価し、全出力を元の入力順へ戻す。点源の最大30倍の誤差係数と数値許容誤差は維持。','- 軌道変化時の根の検証付き再利用を維持。ゼロ速度円軌道の逆モードNaN、初回JITの地球暦Tracer漏れ、t_limマスクと詳細光源座標の互換性も修正。','', '## 測定','', 'KB230598の実観測18系列・77,843時刻。視差+Kepler、14物理パラメータを固定。atol=rtol=1e-3、float64、CPU0・1スレッド。各系列を全時刻一括入力。I/O・モデル構築・コンパイル・warmupは計時外、JAX同期は計時内。通常値7反復、通常の全Jacobian3反復、joint scalar likelihoodの値+勾配7反復。各中央値を使用。LDありはバンド別の係数を使用。再フィット、HMCの実行や収束評価は行っていない。','', '比較前後は同じLOM接続版で、区間包絡と内部の評価順序の再利用が異なる。別の2円盤包絡はこのイベントで改善がなく、証拠を残して撤回した。以前の静的7変数の測定とは物理モデル・変数数が違う。','', '| LD | 通常値の系列間中央値 ms | 通常全Jacobianの系列間中央値 ms | 通常値の改善倍率中央値 | 全時刻joint尤度+逆モード s | 逆モード改善倍率 |','|---|---:|---:|---:|---:|---:|']
for name in ['uniform','paper_ld']:
 x=rows[name];report.append(f"| {name} | {x['series_value_median_ms']:.3f} | {x['series_full_jacobian_median_ms']:.3f} | {x['value_speed_ratio_median']:.3f} | {x['hmc_reverse_seconds']:.4f} | {x['hmc_speed_ratio']:.3f} |")
report += ['', '全77,843時刻をLD群ごとに通常APIへまとめて入力した測定:', '', '| LD | 通常値 s | 全Jacobian s | 通常値の改善倍率 | 全Jacobian改善倍率 |', '|---|---:|---:|---:|---:|']
for x in group_rows:
 report.append(f"| {x['profile']} | {x['value_seconds']:.4f} | {x['full_jacobian_seconds']:.4f} | {x['value_speed_ratio']:.3f} | {x['full_jacobian_speed_ratio']:.3f} |")
report += ['', '1つ目の表の倍率は18系列のbefore/after比の等重み中央値。2つ目の表の倍率は同じ全時刻一括呼出しの反復中央値の比であり、系列別時間の合計ではない。系列を個別に呼ぶ条件の速度はほぼ同じだった。全Jacobianとjoint逆モードは出力範囲が違う。vector-sと従来の時刻別FFI呼出しの209点同条件比較はsummary.jsonに保存した。','', '## 検証と限界','',f"- 全体テスト: {test_result}。C++ unit_core 1/1成功。",f'- 18系列を個別入力した最適化前後で、実イベント両LDの値が完全一致: {values_exact}、状態フラグの完全一致: {flags_exact}。全系列の差はsummary.jsonに保存。',f'- 全時刻をまとめた通常APIの増光率の最大相対差は{max(x["max_relative_difference"] for x in group_parity if x["key"].endswith("__mu")):.3g}。全Jacobianの差もsummary.jsonに保存。',f'- 実イベント16時刻のスカラー尤度で14変数の方向有限差分を3方向・両LD・3刻みで確認。全刻みを含む相対差の最大は{max_fd:.3g}。許容誤差1e-7。刻みごとの全結果はgradient-gate.json。','- 円軌道/Kepler、3座標系、LD有無、視差、逆モード、順不同・重複時刻、s=1通過、ゼロ速度を回帰テストで検証。解析包絡は独立critical quartic解（137位相、s区間内5位置）と照合し、topology遷移をまたぐ証明失敗も検証。','- インストール済みVBMicrolensing 5.5の直接LD値が厳密化しても一致しない2時刻があった。全13時刻を残し、VBMのuniform BinaryMagからLD環積分を独立に構成した。512/1024節点で収束確認。生の不一致、非収束だった点源面積分、最終参照を各JSON/logに保全。初回vbm-check.jsonのvbm_dark列はTol引数を取り違えたため厳密参照に使わない。修正した呼出しはld-independent.json、最終参照はld-annuli-refine.json。最新上流のバグとは主張しない。','- 有限値やgradient_validは独立の精度認証ではない。coverage_uncertified等のフラグを維持し、全域のimage coverageやHMCの科学的妥当性を認証していない。','', '## 再現','', '対象checkoutでmyenvのPythonを使用する。finish_ordered.pyはビルド・関連テスト・方向有限差分・性能比較・全体テストを順に実行し、失敗時に停止する。共有myenvの通常importは別チェックアウトを指すため、各スクリプトはsource/nativeを明示して固定する。before-disks-packageはキャッシュ最適化前のLOM接続版を保存したもの。','', 'source.patchとprovenance.jsonが今回のソース範囲とnativeを特定する。別作業のevidence/backend_cleanup_20261018/run_tests.py、既存ログ・未追跡成果物は今回の差分に含めず保持した。']
(e/'REPORT.md').write_text('\n'.join(report)+'\n')
if (e/'before-radial-package').exists() and not (e/'initial-working-package').exists():(e/'before-radial-package').rename(e/'initial-working-package')
files=[p for p in e.iterdir() if p.is_file() and p.name not in ('SHA256SUMS','finalize.log')]
(e/'SHA256SUMS').write_text(''.join(f'{digest(p)}  {p.name}\n' for p in sorted(files)))
print(json.dumps(summary['profiles'],indent=2));print(test_result)
