# Bennett 補正後の解像度則再検証 (2026-10-01)

## 結論

`master` の commit `b51c00c566667fc2ed1fe640543219f480642002` からnative extensionをビルドし、discoveryと独立holdoutを再実行した。現行production則は新しい実装上でも、holdoutのreference-certified行で全許容誤差の相対・絶対枝、および72組すべてのmixed要求で99%を超えた。

生の再フィットは、実行時の整数`nbin`で評価するとcoverageが99%を割る。discoveryだけを使って実行時と同じ`ceil`丸めで安全オフセットを選び直した候補則は、holdoutで各枝・各許容誤差が99%以上、mixed 72/72組も99%以上になった。候補則はproductionへ反映していない。

## 再実行条件と監査

- コード: `master`、commit `b51c00c566667fc2ed1fe640543219f480642002`。Bennett (2010) 境界補正は `232cc4a` で導入され、今回のbuildでは`bennett_delta_c`のdefault `0.15`を使用。
- 実行host: `rogue1`。Release native extensionを `/tmp/lcbinint-bennett-recal-build` に分離ビルドし、runnerがこのbuild内のextensionをimportしたことをassert。
- discovery: seed `20260803`、200 lens cases、6,000行。
- holdout: seed `77712029`、100 lens cases、2,200行。
- 両runともuniform/linear profile、19段の`nbin` ladder、各grid 15秒のladder予算、4 workers。
- 例外行は両runとも0。case filesとraw row数は期待値どおりで、成功行の幾何入力は旧archiveの対応行6,000/6,000、2,200/2,200と一致。
- magnification referenceは今回のcurrent-code sweepで再生成された。幾何入力一致は確認済みだが、旧reference値を固定した比較ではないため、旧・新の要求`nbin`差をBennett補正単独の因果効果とは解釈しない。
- SGE jobs: sweep `258317`、解析 `258318`。所要時間はdiscovery約132分、holdout約49分。

## 再フィット則

基準許容誤差を`1e-3`として、

```text
Nrel = Crel * (reltol / 1e-3)^(-beta_rel)
Nabs = Cabs * (abstol / 1e-3)^(-beta_abs) * max(abs(Apoint), 1)^gamma
Nmixed = ceil(min(Nrel, Nabs)), capped at 400
```

auto routingは`abs(Apoint) >= 200`でpolar、それ以外はCartesian。

### 生の探索fit

| grid | Crel | beta_rel | Cabs | beta_abs | gamma |
|---|---:|---:|---:|---:|---:|
| Cartesian | 39.654900 | 0.5778151 | 51.705969 | 0.5323619 | 0.3229092 |
| polar | 99.326581 | 0.6399336 | 119.411788 | 0.6093193 | 0.3503290 |

このraw fitは採用候補にしない。`error_budget_law.py`と関連fitは予測値を「次に大きい測定ladder rung」へ丸める一方、C++は連続式を任意の整数へ`ceil`する。そのためladder丸めでのpooled holdout coverage (Cartesian 99.603%、polar 99.771%)は、実際の整数予測を使った最悪tolerance coverage (97.891%、97.879%)を隠していた。実装根拠は [`fit_rules.py`](fit_rules.py:66) と [`finite_source_magnifier.cpp`](../../../src/lcbinint/magnification/finite_source_magnifier.cpp:7470)。

### runtime丸めに合わせたdiscovery-safe候補

raw fitの傾き・形は保ち、discoveryのreference-certified行だけでlog2安全オフセットを選んだ。relativeは各9 toleranceで99%以上、absoluteは各8 supported toleranceで100%となる最小0.005刻みのオフセットを選択。holdoutを係数選択には使っていない。

| grid | Crel | beta_rel | rel offset (log2) | Cabs | beta_abs | gamma | abs offset (log2) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cartesian | 46.347745 | 0.5778151 | 0.225 | 166.832775 | 0.5323619 | 0.3229092 | 1.690 |
| polar | 114.096281 | 0.6399336 | 0.200 | 573.958034 | 0.6093193 | 0.3503290 | 2.265 |

### holdout coverage

`exact`はreference uncertaintyで必要解像度を判定できた行に条件付けたcoverage。`lower bound`はreference-limited行をfinest measured rungに対して評価した値。真の必要解像度はそれ以上の可能性があるため、実際の集団全体coverageを保証しない。

| law | route | relative exact (min) | relative lower bound (min) | absolute exact (min) | absolute lower bound (min) | mixed exact >=99% | mixed minimum exact | identity mismatches |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 現行production | Cartesian | 99.021% | 75.820% | 99.793% | 84.536% | 72/72 | 99.078% | 0 |
| 現行production | polar | 99.185% | 88.285% | 99.894% | 98.969% | 72/72 | 99.185% | 0 |
| 現行production | auto | 99.021% | 76.148% | 99.793% | 84.536% | 72/72 | 99.078% | 0 |
| discovery-safe候補 | Cartesian | 99.078% | 76.382% | 99.793% | 93.112% | 72/72 | 99.078% | 0 |
| discovery-safe候補 | polar | 99.185% | 89.082% | 100.000% | 99.766% | 72/72 | 99.185% | 0 |
| discovery-safe候補 | auto | 99.078% | 76.617% | 99.793% | 93.112% | 72/72 | 99.078% | 0 |

いずれもreference-certified holdoutでは条件付き99%目標を満たした。ただしrelativeおよびCartesian absoluteのlower-bound coverageは99%未満で、reference-censored tailのpopulation-wide 99%は確認できていない。

## holdoutで選ばれる初期`nbin`の差

同じ2,200 holdout入力上で、現行production則と新しいdiscovery-safe候補をauto routeで評価した予測`nbin`。これはwall-time測定ではなく、400 cap適用後の初期解像度の比較。

| tolerance branch | tolerance | 現行 mean / median / p90 | 新候補 mean / median / p90 | mean差 | median差 |
|---|---:|---:|---:|---:|---:|
| relative | 1e-2 | 18.30 / 17 / 27 | 14.82 / 13 / 27 | -19.0% | -23.5% |
| relative | 1e-3 | 57.28 / 50 / 106 | 55.84 / 47 / 115 | -2.5% | -6.0% |
| relative | 1e-4 | 181.63 / 149 / 400 | 205.12 / 176 / 400 | +12.9% | +18.1% |
| absolute | 1e-2 | 135.01 / 79 / 400 | 127.57 / 73 / 400 | -5.5% | -7.6% |
| absolute | 1e-3 | 250.19 / 209 / 400 | 276.43 / 247 / 400 | +10.5% | +18.1% |
| absolute | 2e-4 | 356.96 / 400 / 400 | 399.41 / 400 / 400 | +11.9% | 0.0% |

従って変化は一方向ではない。緩い要求では中央値が下がり、厳しい要求では上がる。特にtight側は400 capに当たる行が多い。`nbin^2`からwall timeへの換算は行っていない。

## 「悪くなった？」への固定`nbin`前後比較

前の表は積分器の前後比較ではなく、現行production則と、runtimeの整数`ceil`で99% holdout coverageを狙った新しい安全候補則の比較だった。新候補のtight側で`nbin`が増えたのは、安全offsetを加えた結果であり、二次精度の証明ではない。

積分器そのものは、Bennett導入直前`6be6faf`と導入commit`232cc4a`のRelease buildを作り、同じholdout入力・同じ`nbin=32,64,128,256`・共通VBMicrolensing輪郭参照で比較した。対象は19レンズ・38行（各レンズの中央値`d/rho`位置、uniform/linear両profile、両グリッドの全ladderが事前sweepで0.5秒以内に測れていた行）。輪郭参照の自己差は最大`5.3e-9`。

結果はグリッドで異なる。Cartesianの中央値誤差はほぼ横ばい。polarは`nbin=256`で中央値`5.54e-6 → 1.21e-5`となり、この標本では約2.2倍。倍増ごとの観測次数も二次には揃わず、polarは導入後`1.97, 1.11, 0.94`、Cartesianは`1.19, 1.16, 0.92`だった。有限の小標本かつ誤差曲線が非単調なので母集団の保証にはしないが、「二次になったからtight側の必要`nbin`が減る」とは言えない。

一方、既存のclean single-lens回帰ケースでは局所効果を再現した。Cartesian `nbin=32`の共通参照`10.0843013911`に対して、導入前の絶対誤差`2.85e-4`、default補正後`7.82e-6`。外側境界補正を切ると`4.53e-4`、`delta_c=0`では`3.18e-3`となった。つまりBennett項は対象条件では効くが、全グリッド・全caustic topologyの積分誤差を二次にするわけではない。default`delta_c=0.15`は安定化guardで、文書にも形式的な二次精度を全域に保証しないと明記されている。外側式(15)もclean endpointのみに適用され、選んだnear-caustic標本では無効化しても値が変わらなかった。

固定`nbin`比較のraw値・toggle結果・再現script・単一レンズ曲線は`bennett-2010-recalibration-20261001/analysis/bennett_commit_ab/`に保存した。詳細は`REPORT_bennett2010_resolution_recalibration.md`の「Fixed-bin pre/post Bennett commit diagnostic」。

## 出力と変更範囲

全case checkpoint、run/build metadata、raw fit、strict-integer validation、JSON比較、詳細reportは次のignored output directoryに保存。旧discovery/holdout raw dataは読み取りのみ。

[`bennett-2010-recalibration-20261001/`](../results/recal2026/bennett-2010-recalibration-20261001/)

主なファイル:

- `REPORT_bennett2010_resolution_recalibration.md`
- `campaign_metadata.json`, `campaign-status.log`, `sge.out`, `resource.log`
- `analysis/input_audit.json`, `analysis/law_validation.json`
- `analysis/strict_integer_candidate/summary.json`, `candidate_laws.json`, `validation.json`
- `derive_integer_safe_law.py` (discovery-only safety selection)

production C++定数、既存raw data、既存の未追跡ファイルは変更していない。handoff自身も未commit・未stage。

## 改善候補の追加調査

current HEADで `delta_c` とpolarの角方向解像度を独立に振った。100 holdout lens casesの中央値 `d/rho` 位置・両profile、polar `nbin=128` の比較では、reference-certified 118行の誤差medianは `2.14e-5 → 1.79e-5` (grid ratio 4→2) と下がる一方、median時間は約1.9倍。`nbin=90, ratio=2` にして近似等workにするとmedian/p90誤差はほぼ同じ、時間は約19%増で、全体の効率改善は確認できなかった。次の有望な検討はglobal ratio変更より角方向の局所適応化。

比較条件・全集計・再現runner/raw出力は [`improvement_probe_20261001/README.md`](../results/recal2026/bennett-2010-recalibration-20261001/analysis/improvement_probe_20261001/README.md) を参照。production code/既存testsは変更していない。
