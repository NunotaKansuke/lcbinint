import json,statistics as S,hashlib,subprocess,difflib,datetime
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parent.parent
runs=[json.loads((P/f'benchmark-release-{j}.json').read_text())['rows']for j in[1,2,3]]
performance=[]
for run in runs:
 for row in run:assert row['all_calls_converged']and row['all_new_and_strict_gradient_calls_fd_checked']
for i,base in enumerate(runs[0]):
 med={k:S.median(r[i]['median_cpu_ms'][k]for r in runs)for k in base['median_cpu_ms']}
 row={k:base[k]for k in['case','limb','rtol','canonical_geometry']};row.update(median_cpu_ms=med,repeat_median_range_ms={k:[min(r[i]['median_cpu_ms'][k]for r in runs),max(r[i]['median_cpu_ms'][k]for r in runs)]for k in med},added_percent=100*(med['replay']/med['value']-1),speedup_vs_old_strict=med['old_strict']/med['replay']);performance.append(row)
checks=json.loads((P/'holdout-release.json').read_text())['rows']+json.loads((P/'holdout-extremes-release.json').read_text())['rows']
for r in checks:assert r['after']['output'][2]and r['after']['output'][3]and r['after']['output'][4]and r['strict']['output'][2]and r['ratio']<=1,r
fd=json.loads((P/'independent-fd-release.json').read_text())['rows']
for r in fd:
 for s in r['steps']:assert all(a['output'][2]for a in s['pair'])and s['error']<=s['budget']
assert '100% tests passed, 0 tests failed out of 22'in(P/'ctest-release.log').read_text()
for name in['vbm','standard']:assert json.loads((P/f'public-{name}-release.json').read_text())['status']=='PASS'
physical=json.loads((P/'physical-release.json').read_text());assert physical['status']=='PASS'
validation=dict(physical_derivatives=len(physical['rows']),physical_max_budget_ratio=max(r['error']/r['budget']for r in physical['rows']),conditions=len(checks),canonical_derivatives=8*len(checks),reference='strict analytic, rtol=1e-6',criterion='abs(delta gradient) <= 1e-4+2e-4*abs(reference); existing public regression criterion, not an adaptive stopping contract',max_gradient_budget_ratio=max(r['ratio']for r in checks),max_flux_budget_ratio=max(abs(r['after']['output'][0]-r['strict']['output'][0])/abs(r['strict']['output'][0])/r['rtol']for r in checks),independent_fd_components=len(fd),independent_fd_pairs=sum(len(r['steps'])for r in fd),independent_fd_converged_value_calls=2*sum(len(r['steps'])for r in fd),independent_fd_max_budget_ratio=max(s['error']/s['budget']for r in fd for s in r['steps']),ctests=22,public_parameterizations=['vbm','standard'],public_parameters_each=10)
summary=dict(validation=validation,performance=performance,target_added_cost_percent=30,target_met_all=all(r['added_percent']<=30 for r in performance));(P/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
files=['src/lcbinint/magnification/algebraic_boundary/triple/'+n for n in['integrator.hpp','radial_panel.hpp','radius_terms.hpp','gradient_replay.hpp','gradient_quadrature.hpp','gradient_angular_chart.hpp','gradient_radial_chart.hpp']]+['python/bind_triple_algebraic.cpp','python/bind_lc.cpp','tests/triple_algebraic/test_gradient_replay.cpp','tests/triple_algebraic/test_public.py','tests/triple_algebraic/CMakeLists.txt','docs/python/triple-algebraic.md']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
provenance=dict(timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),checkout=str(R),host=subprocess.check_output(['hostname'],text=True).strip(),head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),branch=subprocess.check_output(['git','branch','--show-current'],cwd=R,text=True).strip(),source_sha256={str(f.relative_to(R)):sha(f)for f in sorted(set([R/n for n in files]+list((R/'src/lcbinint/magnification/algebraic_boundary').rglob('*.hpp'))+[R/'src/lcbinint/model/triple_lens_geometry.cpp',R/'CMakeLists.txt',P/'kernel.cpp',P/'benchmark.py',P/'holdout.py',P/'holdout_extremes.py',P/'check_fd.py',P/'recheck_analytic.py',P/'check_physical.py']))},binary_sha256={str(p.relative_to(R)):sha(p)for p in[P/'before.so',P/'release.so',next((R/'build-triple-native/lcbinint').glob('_lcbinint*.so'))]},compiler=subprocess.check_output(['c++','--version'],text=True).splitlines()[0],timing=runs[0][0].get('timing','CPU 0; thread_time_ns; three repeats, each 3 warm+12 rotated samples/mode; prepare state reused; frequency not fixed'),build='TMPDIR=$PWD/evidence/triple_gradient_shape_replay/compiler-tmp cmake --build build-triple-native -j2')
(P/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n');(P/'working-tree.diff').write_text(subprocess.check_output(['git','diff'],cwd=R,text=True))
patch=[]
for name in['integrator.hpp','radial_panel.hpp','radius_terms.hpp']:
 f='src/lcbinint/magnification/algebraic_boundary/triple/'+name;patch.extend(difflib.unified_diff((P/('before-'+name)).read_text().splitlines(True),(R/f).read_text().splitlines(True),fromfile='a/'+f,tofile='b/'+f))
for f in files:
 if '/gradient_'in f or f.endswith('test_gradient_replay.cpp'):patch.extend(difflib.unified_diff([], (R/f).read_text().splitlines(True),fromfile='/dev/null',tofile='b/'+f))
(P/'core-phase.diff').write_text(''.join(patch))
lines=['# Triple の値誤差だけで制御する微分経路','',
'値の計算が受理したパネル・根・係数キャッシュ・支持領域の証明を保持し、微分専用の積分を後から追加する経路を実装した。点APIの既定値と LightCurve を `value_mesh` に揃えた。値だけの呼び出しはトレースを確保せず、パラメータ微分を実行しない。旧 `strict` は点APIの診断モードとして残す。','',
'## 検証','',
f'- 14形状の一様/LD・2 tolerances の56条件と、LD係数0.1/0.9/1.0を使う追加30条件：**{validation["conditions"]}条件、{validation["canonical_derivatives"]}微分成分が全通過**。比較対象は strict の rtol=1e-6。',
f'- 既存の検証基準 `abs(delta) <= 1e-4 + 2e-4*abs(reference)` を変更していない。最大比率 {validation["max_gradient_budget_ratio"]:.3f}。値の実測相対差/要求rtolの最大比率 {validation["max_flux_budget_ratio"]:.3f}。',
f'- 別途4形状・14微分成分を2刻みの中央差分で確認：28組、56回の値評価が全て rtol=1e-8 で収束し、比較基準を通過。最大比率 {validation["independent_fd_max_budget_ratio"]:.3f}。値評価は保存済みの accepted-kernel 出力を再利用し、最終 release-kernel の解析微分を再評価した。値の実装はこの間変更していない。',
'- 速度表の2光源については、既存の収束済み有限差分を再利用し、全11物理微分×8条件の88成分も通過。全ての計測呼び出しの収束と、新経路/旧strictの8成分の有限差分整合も確認。',
'- CTest **22/22**。public API の vbm/standard 各10パラメータも、それぞれ2刻みの有限差分検証を通過。',
'- これは上記の範囲の実測検証。微分の誤差は分割の判定に使わず、微分誤差推定は infinity、`gradient_precision_checked=False` のまま。','',
'## 速度','',
'単位 ms。rogue1 / Xeon Gold 6530 / CPU 0 / スレッドCPU時間。各条件・各モードで3 warmup + 12計測、順序を回転させて3回反復し、反復ごとの中央値の中央値を表示。rtol は1e-3または1e-4、atol=0。C ABIから一点積分器を直接呼び、prepared support オブジェクトを保持。計測に各回のplanと積分を含め、コンパイル・I/O・初期化を除く。CPU周波数は固定していない。反復ごとの値と生の時間は JSON に保存。','',
'レンズ位置は `[0, 1, -0.4+0.6i]`、質量は `[0.72, 0.20, 0.08]`。contact は `(x,y,rho)=(0.1,0.15,0.15)`、large_contact は `(0.1258549239677236,0.06379371886791989,0.3)`。', '',
'| ケース | LD係数 | rtol | 値のみ | 旧 strict 微分 | 旧 value_mesh 微分 | 新微分 | 値比追加 | 旧strict/新 |',
'|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in performance:
 m=r['median_cpu_ms'];lines.append(f'|{r["case"]}|{r["limb"]}|{r["rtol"]:g}|{m["value"]:.3f}|{m["old_strict"]:.3f}|{m["old_value_mesh"]:.3f}|{m["replay"]:.3f}|+{r["added_percent"]:.0f}%|{r["speedup_vs_old_strict"]:.2f}x|')
lines+=['',
'旧 value_mesh には前の独立検証で、大光源LDの source_x で9.1%、lens0_xで36%のずれが確認されている（[前回の報告](../triple_ld_local_precision/gradient-recheck/REPORT.md)）。その速度だけを同精度の基準にはしない。旧 strict と新経路では微分誤差による制御の有無が異なり、その差も速度比に含まれる。新旧双方で値の要求rtolは同じ。','',
'**値のみ比で追加30%以下の目標は未達。** LD、特に大光源で旧 strict のコストを大きく削れたが、一様の一部は旧 strict とほぼ同等。','',
'## 変更の要点','',
'- 微分のために全体の値メッシュをリファインしない。受理済みの値パネルを保持し、必要な境界根・標本だけ局所的に補修する。追跡が失敗した半径だけ全根を数え直し、他の仕事は保持する。',
'- 接触位置の証明が既に算術精度まで狭ければ再証明しない。粗い位置だけ、パネル構築より前に精密化する。',
'- 半径方向の近接する実/複素イベント、角度方向の小さな正の谷に専用の双曲線座標を使う。座標変換後の区間は通常の半分のGauss次数で積分する。',
'- 複素イベント探索の汎用自動微分を、必要な空間微分だけの直接式へ置換。テストでは実軸上の既存物理jetと、複素点での汎用jetの両方に照合する。',
'- 値用の高速なノルム上界を共有し、微分に必要な実内積だけを計算する。標本の丸め誤差で局所的にquadへ昇格し、根自体の精密化条件は別に保持する。',
'- rho微分の正規化には微分用積分で既に得た光量を使う。粗い返却値を代入して `2*delta(mu)/rho` の誤差を混入させない。返却する値は指定された値精度のまま。','',
'## 残る仕事','',
'残る主な追加コストは、微分専用の半径・角度積分と境界根の微分である。一様では値側の既存節点を使う第一種重みの積分、LDでは谷の特異部分を解析的に取り出して角度標本を減らす方法が次の候補。これらは今回の採用実装では未検証。','',
'## 再現用ファイル','',
'- `holdout-release.json`, `holdout-extremes-release.json`：86条件の入力、全8成分、比較基準、収束状態。',
'- `independent-fd-release.json`, `independent-fd-values-accepted.json`, `recheck_analytic.py`：保存済みの値評価と最終解析微分の比較。',
'- `benchmark-release-{1,2,3}.json`, `benchmark.py`, `kernel.cpp`：全4モードの生のCPU時間。',
'- `ctest-release.log`, `public-{vbm,standard}-release.json`：最終テスト。',
'- `provenance.json`, `working-tree.diff`, `core-phase.diff`, `SHA256SUMS`：ソース、dirty状態、バイナリの同定。既存のdirty変更を維持し、コミットはしていない。',
'- `reduced.so`, `holdout-reduced.json`：探索と角度点を一括削減した案は4条件で不合格。',
'- `smart-pairs.so`, `holdout-smart-pairs.json`：近接角度だけへ実イベントの組を限定した案は2条件で不合格。採用していない。','']
(P/'REPORT.md').write_text('\n'.join(lines))
print(json.dumps(summary,indent=2))
