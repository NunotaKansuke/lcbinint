# 通常API・実装コメントの整理レビュー

対象は `experiment/algebraic_boundary`、開始コミットは `6fbab685a47d63f8cb5fdd6f0617f6c428ef9582`。ユーザーの整理依頼により凍結を解除し、正式な実験checkoutだけを変更した。コミット・プッシュは実施していない。

## 実装と公開名

- `LightCurve()` は既に、静的・単一ソース・二重レンズで代数境界経路を自動選択していた。既存の point/hex → caustic-aware seed → seeded radial frontier / nested Fejer を維持し、通常APIの値・微分と明示指定の一致、JAX JIT/JVPとnative tangentの一致を追加検証した。
- 現行 `src/`、`include/`、`python/`、公開README、`docs/python/`、CMakeに残る旧Holonomic表記を除去した。過去の `docs/`・`evidence/` の記録名・パスは来歴として保存した。
- 開発段階名、古い計測割合、現在の実装を説明しない長いコメントを整理した。数式、浮動小数点の前提、topologyの判定、再評価条件は保持した。
- 参照のない内部関数 `invalid_gradient_stop`、`tangency_determinant`、`reciprocal_t_from_u`、`reciprocal_u_from_t` をvalue/tangent両方から削除した。Pythonの未使用ローカル変数2個と、デフォルト値が常に存在するため到達しないmissing-parameter検査も削除した。
- `t0` と `t_0` などの別名を同じ辞書に渡す際、既定パラメータ辞書へのupdateでnative解釈の優先順位が変わる不具合を修正した。別名を入力順で正規化してからnativeへ渡す。両順序の値と微分を回帰対象にした。
- READMEの微分候補欠落時の説明を修正した。代数境界経路は有限候補がなければ明示的エラーを返す。

## テストの移行

初回の全体実行では68件失敗、437件成功、3件skipだった（追加したデフォルト経路2件を含む）。古いテストが別backendや以前の戻り値を前提としていた。

- Cartesian/Polar・flood fill・既存batch・warmupを検証するテストは `finite_source_backend="default"` を明示する。通常APIの自動選択を変更して旧テストへ合わせてはいない。
- `LightCurveInfo.magnifications` と収束・support・statusを別々に検証する。有限候補を保持する現行契約に合わせ、未収束時のNaN/例外前提を更新した。精度判定の数値閾値は緩めていない。
- 診断用子プロセスにも選択したbuildを `LCBININT_PROBE_BUILD` で渡す。
- 公開されていない `lcbinint.polynomial_roots` を要求する従来テスト3件は既存skipのまま。C++ unit_coreとJAX polynomial/imageのテストは実行した。

## 固定値2件の扱い

数値アルゴリズムを変えていない現行環境で、古い固定値2件が一致しなかった。回帰用snapshotを更新し、それぞれの比較閾値（1e-8と1e-9）は維持した。これらは計算結果を固定するテストであり、その閾値で独立精度認証したという意味ではない。

| checkpoint | 以前の値 | 現行値 | 相対変化 |
|---|---:|---:|---:|
| native Cartesian planetary、bins=128 | 17.450204716764 | 17.450205542801175 | 4.73e-8 |
| JAX polar、resolution=64 / angular=4096 | 95.4330060008795 | 95.43212877217398 | -9.19e-6 |

参考にVBMicrolensing 5.5でも比較した。planetaryのBinaryMag2はTol=RelTol=1e-6/1e-8/1e-10で17.45020489453252 / 17.450204793430558 / 17.450204792884666。polar入力と同じsource座標のBinaryMagDark(a1=.4)はTol=RelTol=1e-6/1e-8で95.42482897306509 / 95.42478373025475だった。後者とJAX固定格子値の差は約7.7e-5相対であり、snapshotの1e-9閾値を科学精度と解釈してはいけない。

再ビルドしたnativeのSHA256は凍結時と完全一致：

`3ec02a99330c161a83d3412b196fa16bf24b753c8b1330aca9b2c8ce54a1e9c7`

`python/lcbinint_jax/` は今回変更していない。ネイティブhashの一致と合わせ、上記固定値不一致は今回のC++整理による数値変化ではない。新たな速度改善や独立した精度認証は主張しない。

## 再現コマンド

正式checkoutで、既存の `build-route-unified` とmyenv Pythonを使用した。

```bash
cmake --build build-route-unified -j2
PYTHONDONTWRITEBYTECODE=1 \
TMPDIR="$PWD/build-route-unified" \
XLA_FLAGS='--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1' \
/home/nunota/.miniconda3/envs/myenv/bin/python \
  evidence/backend_cleanup_20261018/run_tests.py \
  -q -p no:cacheprovider \
  --basetemp=evidence/backend_cleanup_20261018/cleanup_final_temp \
  tests/regression tests/jax_ir --tb=short
ctest --test-dir build-route-unified --output-on-failure
git diff --check
```

`run_tests.py` はOMP/OpenBLAS各1 threadと明示buildのimport検査を行う。最終Python変更は既存buildのpackageへ同期し、sourceとbuildのファイルhashを確認した。C++は再ビルド済み。最終結果は `tests-final.log`、C++は `ctest.log`、初回失敗の詳細は `tests-initial.log` を参照。

## 最終結果

- Python全511件：508成功、3 skip、失敗0。所要303.23秒。
- C++：unit_core成功（登録テスト1/1）。
- RuffのF系検査（変更した公開Python実装2ファイルと代数境界回帰テスト）：通過。
- `git diff --check`：通過。
- 現行ソース・公開API・公開Python docs・README・CMakeのHolonomic表記：0件。
- 一時テスト出力と中間ログは整理し、初回全体ログ・最終全体ログ・最終build・C++ログだけを保存した。既存の未追跡研究資料は削除していない。

新たな数値精度認証や全条件での最速性を主張する変更ではない。既存の対応範囲、seed support未証明の診断、内部のcontact retry / source-disk repairは維持している。
