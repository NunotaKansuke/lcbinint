# トリプルレンズ algebraic 実装の引き継ぎ

本資料は `37e7f6118a656455aad95b5a88e08bbc0b8f8f49` の実装と保存済み検証記録を基準にする。
通常APIへの統合と共通固定費の削減まで実装・コミット・push済み。
今回の作業は一旦区切る判断であり、全ケースでの速度目標達成を意味しない。
新しい作業を始める前に、現在のHEAD・dirty差分を確認すること。

## 1. 最初に把握する状態

| 項目 | 確認済みの状態 |
|---|---|
| ホスト | `rogue1`、Intel Xeon Gold 6530 |
| 作業checkout | `/rogue1_8/nunota/lcbinint/experiments/algebraic_boundary` |
| ブランチ | `experiment/algebraic_boundary` |
| 実装の区切り | `37e7f611` — Default triple light curves to algebraic routing and reduce shared work |
| リモート | `origin/experiment/algebraic_boundary`。push時にHEAD一致を確認済み |
| native build | 上記checkout内 `build-triple-native`、Release、OpenMP OFF、JAX FFI OFF |
| 使用Python | `/home/nunota/.miniconda3/envs/myenv/bin/python` |
| 未完了の計測 | 本資料作成時点ではなし。48条件の最終比較は完了 |

親の `/rogue1_8/nunota/lcbinint` と、このcheckoutを取り違えないこと。
既存checkoutを使用し、新しいworktreeを勝手に作らない。
`/home`、`/tmp`を作業用scratchに使わず、既存のproject内出力先を使う。

実装コミット後にも、別作業の変更が残っている。本資料作成時点で以下は未コミットであり、今回のnative tripleコミットに含めていない。

- `docs/jax-cpu-inverse-ray-mvp.md`、`docs/numerical-methods.md`、`docs/computed_candidates.md`。
- `python/bind_jax_ir.cpp`、`python/lcbinint/jax_backend.py`、`python/lcbinint_jax/{api,source_plane}.py`。
- `tests/jax_ir/{test_multipole,test_public_contract,test_source_plane}.py`。
- `evidence/backend_cleanup_20261018/run_tests.py`。

このほか未追跡の過去evidenceが多い。reset/clean/一括addは避ける。
`git status --short -uno`でtracked差分を先に確認し、必要な場所だけ未追跡ファイルを調べる。

## 2. 引き継ぐ設計思想

1. **要求する誤差は値だけ。** `atol + rtol*abs(mu)`で積分の追加計算を決める。
   微分誤差の推定・相対許容誤差・それを理由としたrefinementを復活させない。
   ただし解析微分の実装精度は、独立した有限差分・解析式でオフライン検証する。
2. **値と微分は専用に最適化する。** 微分経路は値と微分を同じ積分点で一緒に運び、
   完了した値積分を後から丸ごと再実行しない。値のみでは微分特有の計算を呼ばない。
3. **binaryの実装を参照する。** caustic enclosure、seed完全性、境界の接続、誤差推定、
   キャッシュの再利用条件はバグ修正を重ねた箇所。triple専用の重複機構を安易に増やさない。
4. **通常はbinary64。** unresolvedな端点・サンプルなど、必要な局所だけquadへ昇格する。
   quadがprofileに見えることは、そのquadが不要だという証拠ではない。
5. **追加計算時に既存の仕事を捨てない。** nested求積点、radius packet、物理端点、
   探索frontier、昇格済みgeometryを保持し、必要な部分だけ足す。
6. 旧D14/holonomicは現在のtriple主経路ではない。削除済みのsource-disk積分shortcutや
   微分誤差を要求する「strict」ポリシーを高速化の名目で戻さない。

コード中の `triple_strict_support` は厳しい**値の要求精度**に対する全support探索と
exact-epochキャッシュの内部名であり、微分誤差ポリシーではない。

## 3. 公開APIとサポート範囲

普通のnative `LightCurve(lens="triple")` が、対応するstatic・single-source・一様/線形LDに対し
algebraic controllerをデフォルト選択する。別の光度曲線APIやbackend指定は不要。

```python
import lcbinint as lc

model = lc.LightCurve(
    lens="triple", param_type="vbm", ld_c=0.5,
    options=lc.Options(finite_source_tol=0.0, finite_source_reltol=1e-4),
)
p = dict(t0=0.0, u0=0.15, tE=1.0, alpha=0.2, rho=0.15,
         s=1.0, q=0.2, q2=0.08, sep2=0.7, ang=2.1)
value = model.magnification([0.1], p)
tangent = model.magnification([0.1], p, with_gradient=True)
detail = model.info([0.1], p, with_gradient=True)
print(tangent.gradient_parameters, tangent.gradients)
print(detail.diagnostics["finite_source_method"])
```

- 通常APIの10微分列：`t0,u0,tE,alpha,rho,q,s,q2,sep2,ang`。角度はrad。LD係数は固定。
- `param_type="vbm"` と `"lcbinint"` はgeometry規約が異なる。s/sep2の意味を混ぜない。
- `rho=0`は点光源と解析微分。正半径でもpoint/hexを受理すれば積分を省略する。
- orbital motion、parallax、xallarap、binary source、quadratic LD、JAX tripleはこのnative
  controllerの対象外。非対応の既定モードは既存backendを保つ。これらの性能・精度は今回認定していない。
- 明示的 `finite_source_backend="default"` はlegacy router。通常の新デフォルトと区別する。
- `info()`は診断用。性能比較の通常呼出しは `magnification()`。

単体の物理座標APIは `lc.triple_algebraic(lenses=..., masses=..., source=..., rho=..., limb=...,
with_gradient=..., atol=..., rtol=...)`。こちらは積分器を直接評価する入口であり、
通常LightCurveのpoint/hex経路選択を含む測定とは分ける。
質量は正・合計1、位置は相異なる。距離は全質量Einstein半径単位。
物理微分は `source_x,source_y,rho,m1,m2,lens0_x,lens0_y,lens1_x,lens1_y,lens2_x,lens2_y`。
質量微分では `m0=1-m1-m2`。canonical微分は8成分で、frameのpullbackで物理座標へ戻す。
詳細は [公開API資料](python/triple-algebraic.md)。

## 4. 呼び出しの流れと読むべきコード

| 段階 | 主なファイル / シンボル |
|---|---|
| Pythonデフォルト選択 | `python/lcbinint/__init__.py` / `_default_finite_source_backend` |
| native微分と10列への変換 | `python/bind_lc.cpp` / `triple_algebraic_gradient` |
| native値のモデル入口 | `src/lcbinint/model/lens_model.cpp` |
| 共通scalar選択と積分入口 | `src/lcbinint/magnification/finite_source_magnifier.cpp` / `triple_algebraic_epoch<Gradient>`、`algebraic_boundary_triple_mag/jacobian` |
| 点像・根の継続・完全性検査 | `src/lcbinint/magnification/point_source_magnifier.cpp` |
| point/hexの値と暗黙微分 | `src/lcbinint/magnification/triple_approximation.hpp` |
| 座標正規化とpullback | `src/lcbinint/magnification/algebraic_boundary/triple/geometry.hpp` |
| caustic clearance / regular支持領域 | 同 `regular_support.hpp` / `PreparedRegularSupport` |
| 全stationary境界イベント | 同 `radial_events.hpp`、`event_surface.hpp` |
| 積分dispatch / 値controller | 同 `integrator.hpp` / `integrate`、`integrate_value` |
| 値・微分を同時に運ぶcontroller | 同 `fused_integrator.hpp` / `integrate_coupled` |
| 微分のradial panel | 同 `patterson_stream.hpp` / `PattersonPanel`、`FejerPanel` |
| 値panel、半径packet | 同 `radial_panel.hpp`、`radius_terms.hpp` |
| 角度境界とshape微分 | 同 `angular_topology.hpp`、`shape_transport.hpp` |
| 局所quad | 同 `local_precision.hpp` / `GradientRay`、`ValueRay` |
| fold近傍の解析的control | 同 `fold_leading_control.hpp` |
| binaryの参照実装 | `src/lcbinint/magnification/algebraic_boundary/`直下の `seeded_radial_frontier*.hpp`、`root_pair.hpp`、`parameter_tangents.hpp`、`quadrature_error_policy.hpp`等 |

同じディレクトリに実験用のstream/transportが多数ある。ファイル名だけで現在の主経路と判断せず、
`integrate()`のdispatchから辿ること。

### 4.1 scalar経路選択

- method ID **0**：点光源。正半径ではcurvature指標が値予算内、認証されたcaustic clearanceが
  `max(20,kinji_threshold)*rho`以上、認証物理像数が一致する必要がある。
- method ID **1**：hexadecapole。既存13点stencilとLD式を使い、
  `max(5,hex_threshold)*rho`のclearance、全stencilでの像数整合、4次補正の値予算を確認する。
- method ID **7**：上記を証明・受理できなければimage-plane algebraic積分へ進む。

描画用caustic polylineを毎回作って距離判定する設計ではない。
連続critical-curve enclosure treeを経路選択と積分support証明で共有する。

### 4.2 現在の求積則を正確に把握する

**微分のデフォルトはFejérへ全面移行していない。**
`integrator.hpp::integrate<true>()` は `integrate_patterson<true>()` を呼ぶ。

- 値のみ：`integrate_value` / `RadialPanel`を使うnested求積。
- 微分あり、`rtol >= 1e-4`：専用Patterson panel。ただし孤立したsmooth componentでは
  既存のendpoint-weighted規則を使う場合がある。
- 微分あり、`rtol < 1e-4`：`integrate_coupled<true>`のmixed transportを使う。
- `integrate_fejer_first_order` は実装・回帰テストがあるが、現在の通常dispatchではない。

`triple_algebraic_nested_fejer`という診断文字列だけでは、微分の実求積則を判定できない。
値と微分の両経路とも値だけでrefinementを決めるが、同一の半径meshや計算量を強制していない。
そのため一部条件では微分ありが値のみより速いこともある。直ちにバグとも正常とも決めず、
dispatch・使用panel・support処理と独立精度を調べる。

### 4.3 キャッシュと境界の注意

- `triple_support_preparation()`のthread-local準備を値/微分で共有する。fluxや微分値のキャッシュではない。
- レンズ形状の近い変更ではtreeのgeometryを更新する。新sourceの証明は毎回必要。
- `triple_strict_support()`は厳しい値精度での全planを、geometry/source/rho/budgetの一致時だけ再利用する。
- supplied planにはcanonical geometry/source/rhoのidentity検査がある。他epochのplanを直に渡さない。
- regular探索は同一frontierを最大1024 boxまで継続する。ユーザーのevent budgetは尊重する。
  従来の256での打切りから全域fallbackへの移行が、近接配置で大きな無駄だった。
- 近傍sourceの前イベントは角度partitionの回転hintに使うだけ。全周は再証明する。
  exact source反復では既定partitionを使う。境界の完全性をhintで代替しない。
- 値のみには値誤差で上界評価できる微小componentの省略がある。微分側ではその省略を受理しない。
  微分誤差要求を設けた意味ではなく、移動境界を微分するためのsupport条件である。

## 5. 採用済みの改善と戻してはいけない変更

- degree10根の同時継続でpair反発項を1回計算して正負を配る。係数絶対値を根ごとに再計算しない。
  残差とVietaによる完全性検査、cold retry等は維持。
- 通常範囲の複素逆数だけ軽量化。一般Newton除算は標準のscaled complex division。
  `a*conj(b)/norm(b)`への一般置換は中間積underflowの危険があり**不採用**。
- 曲率を実成分kernelで計算し、局所quadで同じ半径のGradientRay/ValueRayを使い回す。
  各微分方向のquad除算を共通の随伴ベクトルへまとめる。
- 角度多項式の小さな二項係数は正確な整数表を使う。
- nested求積の**独立なold/fine差**を保持する。ノードを共有するembedded/fine差が小さくなっただけで
  誤差を置き換える削減は、過去に値の精度回帰を起こした。interpolation witness floorも残す。
- Fejérの最低stage削減、early repair、無条件double化などは、過去の実験で微分精度や収束に問題があった。
  存在すれば `evidence/triple_fejer_boundary_shape/REPORT.md`、`triple_contact_ld_algorithm/REPORT.md`、
  `triple_ld_local_precision/REPORT.md`を参照。ローカル限定の過去資料なので新cloneにあるとは限らない。

## 6. 最終性能と到達点

最終のmatched before/after比較：12軌道 × 一様/LD(c=.5) × rtol=1e-3/1e-4 = **48条件**。
各軌道65点。値のみの削減率中央値20%、値＋微分16%。近接配置では約40〜46%削減。
これは48条件を等重みで見た中央値で、一般の全光度曲線に保証する速度ではない。

代表値は以下。通常API、relative=1e-3、absolute=0、warm中央値、単位ms/65点。
VBMは値のみ。旧値は今回の最終最適化開始時に保存したdirty checkoutのDSOであり、
`37e7f611`直前のHEADだけをビルドしたものではない。

| ケース | 値のみ旧→新 | 値＋微分旧→新 | SinglePoly | MultiPoly | NoPoly |
|---|---:|---:|---:|---:|---:|
| 非接触hex主体・一様 | 6.040→3.359 | 6.362→3.713 | 6.860 | 8.827 | 16.304 |
| かすめる・一様 | 17.122→14.785 | 22.438→20.014 | 8.446 | 11.104 | 26.435 |
| 近接配置・一様 | 19.216→11.769 | 34.277→18.439 | 10.268 | 13.595 | 32.029 |
| かすめる・LD | 18.179→15.751 | 32.185→29.325 | 23.089 | 30.138 | 72.947 |
| 近接配置・LD | 20.962→13.209 | 38.314→23.024 | 33.992 | 45.627 | 120.909 |
| 大光源・LD | 43.682→42.309 | 66.201→65.118 | 291.495 | 396.347 | 994.260 |

**未達の目標**：一様の接触ケースではまだSinglePolyに負ける。
LD微分の追加費用30%以内も未達。上表でかすめるLDは約86%、近接LD約74%、大光源LD約54%増。
大光源LDの今回の改善は数%にとどまる。性能目標を全部達成済みと引き継がないこと。

### 比較の約束

- VBM **SinglePoly / MultiPoly / NoPolyを必ず分ける**。相手の方式を変えて単一の「VBM」と呼ばない。
- VBM5.5、`Tol=0`・`RelTol=request`、linear LD profile。これは要求された相対誤差のみの比較。
  `Tol=0`はVBMの`corrquad<Tol`によるpoint shortcutを無効にするので、遠方の大差をVBM既定性能と説明しない。
- CPU0固定、各engine独立プロセス、1thread、逐次・順番回転/反転。2 warmups＋8 measured calls。
  thread CPU時間でimport/IPC/serializationを除外。CPU周波数・外部負荷は固定していない。
- constructor＋first、warm、sを微小に交互変更するgeometry更新を区別する。
- 同時にbuild、参照計算、profileを回さない。異なる測定日の絶対時間差で改善を主張しない。
- `point_base`はmode0の診断用ablationであり、有限光源の同等な競合計算でも、正確なstage timerでもない。
- **積分器だけの比較には自然に積分へ行く点を使う。** far/hex点の直接積分だけで優劣を評価しない。
  通常APIの監査ではfar/hexも必要だが、route数を明記する。`near_mixed`は非接触専用ケースではない。
- 差が出ても一方が正しいとは即断しない。入力・座標・精度・buildを揃えて独立の厳しい参照で確認する。

## 7. 検証済みのことと限界

- C++ **30/30**、現在のdefault API回帰 **27 pass / 141 deselected**。
- 7配置×複数条件の**1008 scalar出力**をVBM SP/MP、relative1e-7・absolute0と照合し、要求誤差超過0。
- 点光源1792点/実装の独立診断で全status=0。VBM3方式との最大相対差約5.3e-10。
- 最終48条件・値/微分の**6240 epoch構成**で失敗0、無効微分flag0、両経路のmethod不一致0。
  保存した初回・warm・geometry更新の全呼出しも非ゼロstatus/無効微分flag0。
- 前回独立計算した厳しいSP/MP参照は同一cases.jsonを確認して再利用。
  364 source点×両精度×両経路 = **1456 scalar比較**、要求誤差超過0、最大相対差約3.75e-4。
  全6240点に厳しい参照がある意味ではない。
- 通常APIの回帰では10列を2つの差分幅で検査。GradientRayの8方向は一般promoted方程式とのC++比較を通過。
  今回のbefore/after微分の最大差は `abs(a-b)/(1+max(abs(a),abs(b)))` で約1e-4。
  before/after一致それ自体は独立精度保証ではない。
- `gradient_valid`は有限で使用可能な解析微分・support等の状態flagであり、全微分の精度証明ではない。
  静的な水平軌道中心の限定検証。全配置・動的モデルまで認定していない。

追加の旧point/safety suiteは18 pass / **9 fail**。
保存した変更前packageでも同じ9件が失敗し、新規失敗は0だった。
旧inverse-ray既定値や削除済みwrapper属性を期待するテストが残っている。
全テストgreenとは報告しない。対象は `tests/regression/test_triple_lens_point_source.py`。
具体的な失敗名は最終evidence bundle内の `legacy-test-comparison.json`。

## 8. 証拠の読み順と持ち運び

1. [通常API統合の設計](../evidence/triple_default_pipeline/IMPLEMENTATION.md)
2. [統合時の検証](../evidence/triple_default_pipeline/REPORT.md)
3. [広範囲の内訳監査](../evidence/triple_broad_api_audit/REPORT.md)
4. [最終最適化と48条件の表](../evidence/triple_max_work_reduction/REPORT.md)
5. 最終folderの `summary.csv` / `summary.json`、`provenance.json`、`audit.py`。

3つのfolderはいずれも `validation-artifacts.tar.gz` と `committed-artifacts.json` をcommit済み。
archiveには入力、raw JSON、検証log、必要なsnapshot等を保存している。
巨大なnative DSO、object、perf.dataはcommitしていない。
新cloneでrawデータを見るには**各folder内で**展開する。

```bash
cd /rogue1_8/nunota/lcbinint/experiments/algebraic_boundary
for part in triple_default_pipeline triple_broad_api_audit triple_max_work_reduction; do
  (cd "evidence/$part" && tar -xzf validation-artifacts.tar.gz)
done
```

既存checkoutでは展開先ファイルを先に確認すること。必要なら別のproject内ディレクトリへ展開する。
manifestはarchive採取時のバイト列hash。native DSOのhashはprovenanceに残るが、
新buildはtoolchain等でhashが変わりうる。baseline DSOは元checkoutの
`evidence/triple_max_work_reduction/before-package/`にだけ残る。
**新cloneで最終before/after測定を完全再実行するにはbaseline packageの復元・再buildが必要**。
保存rawデータの検査はarchiveだけでできる。

profile内訳は最終最適化**前**の測定である。
旧strip済みDSOと別relinkの `.text/.rodata/.eh_frame` の一致確認後にsymbolを解決した記録で、
新DSOへそのsymbol mapを流用しない。

## 9. 再開・検証コマンド

既存buildを使う。まずbranch/dirty/import先を確認し、buildと計時を重ねない。

```bash
cd /rogue1_8/nunota/lcbinint/experiments/algebraic_boundary
hostname
git branch --show-current
git rev-parse HEAD
git status --short -uno
mkdir -p evidence/triple_max_work_reduction/compiler-tmp
TMPDIR="$PWD/evidence/triple_max_work_reduction/compiler-tmp" \
  cmake --build build-triple-native -j2
OPENBLAS_NUM_THREADS=1 taskset -c 0 \
  ctest --test-dir build-triple-native --output-on-failure -j1
```

editable import finderが別buildを選ぶことがある。Python回帰は以下のようにimportを固定する。

```bash
OPENBLAS_NUM_THREADS=1 /home/nunota/.miniconda3/envs/myenv/bin/python - <<'PY'
import sys
sys.meta_path = [f for f in sys.meta_path if '_lcbinint_editable' not in str(f)]
sys.path.insert(0, 'build-triple-native')
import lcbinint, pytest
print(lcbinint._native.__file__)
raise SystemExit(pytest.main([
    '-q', 'tests/regression/test_triple_default_pipeline.py',
    'tests/regression/test_algebraic_boundary_unified.py',
    '-k', 'triple_default_pipeline or ordinary_api_selects or '
          'default_backend_preserves_parameter_alias_order or '
          'default_call_preserves_reliability or value_only_native_result_omits',
    '--tb=short',
]))
PY
```

計測scriptは `rows/*.json` の既存条件をskipする。
**新しいコードを測るとき、旧rowsを残して起動すると旧結果を誤って再利用する。**
script一式を新しいproject内evidence folderに複製し、入力・baseline・出力先を確認してから動かす。
`validate_matrix.py`や`point_check.py`は同名JSONを上書きするので、既存証拠を保存してから実行する。
最終計測は一度exit143で中断し、完了済み26条件を残して未完了22条件だけ再開した。
条件内の測定方式・source・DSOは変えていない。完了状態は最終status.jsonで確認できる。
長いrunを続ける場合、PTY/session IDだけをdurableなbackground起動と呼ばない。

## 10. 将来再開するなら

現在はユーザー判断で一旦区切っている。最適化を勝手に継続する必要はない。
再開を依頼された場合の優先対象は次の通り。

1. **最終DSOでLD積分本体を再profileする。** 旧profileでは大光源LDの約8割が積分本体。
   旧割合を最終版の測定値として扱わず、angular評価回数、端点/complex fold処理、quad昇格、
   radial panel数を切り分ける。LD微分の30%目標に効く仕事量削減を探す。
2. **一様の接触点でSinglePolyとの差を詰める。** 通常APIのpoint/hex固定費と、
   integral内部のsupport/event証明を混同しない。自然にmethod7となる点で測る。
3. Fejérへの微分経路移行を再検討するなら、既存の `integrate_fejer_first_order` と
   binaryを比較し、失敗済み低stage案をそのまま戻さず、値と全10微分の独立検証から始める。
   Fejérの方が速いという予想は、現時点のtripleデフォルトで実証済みではない。
4. 旧9件のテストの契約整理は別の明示的作業として扱える。旧routerを試すならbackendを明示し、
   新デフォルト回帰と区別する。失敗を消すためにassertionだけを弱めない。

大きな速度向上は未検証。要求精度を緩める、微分を省く、証明を候補で置き換える、
必要な局所quadを無条件にdouble化する方法は、この引き継ぎの設計方針に反する。
