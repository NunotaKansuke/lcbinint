# Triple algebraic: 時間の内訳

計算エンジンは変更せず、9ケース × 一様/LD(u=0.5) × rtol=1e-3/1e-4、atol=0の直接一点積分を調べた。通常・接触・回転した接触・大光源・共線・非対称・対称・惑星質量比・遠方を含む。VBMの再比較は今回実施していない。

## 測定

- rogue1 / Intel Xeon Gold 6530、CPU 0に固定、数値ワーカーは常に1つ。ビルドと本測定の同時実行なし。
- 既存のkernel.soと同じ計算経路。9回の中心点ウォームアップ後、同じ8座標（中心から0.3 rhoの円周）を16巡する。U/LDは各入力で呼ぶ順序を交互に反転し、別々の永続PreparedRegularSupportを使う。1条件128回、全4608回。フレーム変換、Python dispatch、プロセス起動、I/Oはタイマーの外。
- 大区分のsteady_clockは準備、準備未完了時の追加全域探索、積分の3区間。準備の中には必要に応じたresultant構築・未解決領域の証明も含む。追加全域探索だけを「イベント探索全体」と取り違えない。
- 詳細は同じ8座標を繰り返す独立のperf cycles:u / 997 Hz / DWARF 8192バイト測定。約1.4–2.7秒/条件。9回のウォームアップもサンプリングには含む（最短条件でも本計算480回）。プロファイル付きの時間は速度値には使わない。
- 詳細分類は各サンプルを呼び出し元に基づき一度だけ割り当てる。親子のinclusive率を足さない。stack切断・初期化などの未分類分も分母に残す。重い準備関数は大きなスタックを使い、親が消える場合があるためsupport_rawやradial_event_plan自身からも分類する。分類規則はanalyze.pyに保存。割合はサンプル推定で、細かい1%単位の差を確定値とは扱わない。
- 大区分は時間、詳細はCPU cycle比率であり、平均・中央値の違いもある。詳細率を中央値に掛けた値を厳密な内訳時間とは呼ばない。各区間の中央値の和は全体中央値に一致しない。加算可能な平均値もsummary.csv/JSONに保存した。
- counters.jsonは各8点を別プロセスで2回反復し、2回目から構造カウンタを取った補助測定。永続ストリームの時間とは混ぜない。quadはサンプル数であり、高精度の端点求解の全演算数ではない。

## 観測と次の候補

1. **通常ケースのLDそのものは小さい。** 対応する呼び出し同士の全体時間比の中央値は、regularで両rtolとも約1.07。準備は約0.05 ms、角度根の追跡・証明は総サイクルの約4割。これまでの「LDが一律70%増」という理解はこのケースには当てはまらない。近傍を動かした通常点ではnative seed solve=0、継続seed hit=128/128。通常経路のseedを毎回作り直すことが主因という証拠はない（このカウンタはcontact側の全native処理を数えるものではない）。
2. **接触の一様は角度根・証明とresultant係数の両方が大きい。** rtol=1e-4のcontactでは約38%が角度根・証明、約23%がresultant係数構築。準備時間はU/LDとも約0.41 ms。接触固定費を削るなら、係数構築のレンズ依存部分の再利用と未解決領域の処理が検討対象。ただし符号保証を維持した高速化は未検証。
3. **難しいLDには局所高精度と角度修復が効いている。** rtol=1e-4のcontact LDは約15%が局所高精度、約15%が通常角度積分、約28%が角度根・証明。large LDでは局所高精度約25%、通常角度積分約20%、修復約14%。単純なradial controllerの固定費と見なすと誤る。端点の高精度化・修復の再利用と必要範囲を絞る設計を次に検討する価値がある。高精度を外してよいという結果ではない。
4. **asymmetricの支配項は全域イベント証明の残り。** 一様rtol=1e-4でresultant後の隔離・補完が約39%、係数構築が約17%。補助カウンタではresultantの上限256ノードに当たる入力があり、その後も2次元の物理領域証明が残る。collinearにも同種の残りがある。この2ケースはLDの積分だけを削っても限界がある。
5. **rtol依存が薄い理由も分かれる。** regularの準備は両rtolで約0.05 msのまま、継続半径数は中央値12→20。contact一様は約109→144、large LDは角度評価数約3017→8797。固定費と適応積分の両方があり、rtol=1e-3で遅いことを誤差の過大見積もりだけで説明する証拠は今回ない。誤差推定の校正自体は別の検証が必要。

次の優先順位は、(a) 難しいLDの端点高精度化・修復、(b) 一様を含む角度根・証明の再利用、(c) asymmetric/collinearのresultant未解決領域、(d) resultant係数構築の共通化。これは測定に基づく候補で、速度改善の実証ではない。

## 全条件の時間

単位ms。各値は128回の中央値。LD/Uは同一入力を対応付けた比率の中央値。

| case | rtol | U/LD | 全体 | 準備・イベント | 追加全域探索 | 積分 | LD/U |
|---|---:|---|---:|---:|---:|---:|---:|
| asymmetric | 1e-03 | U | 1.4010 | 0.9784 | 0.00004 | 0.4470 | 1.019 |
| asymmetric | 1e-03 | LD | 1.4444 | 0.9894 | 0.00004 | 0.4809 | 1.019 |
| asymmetric | 1e-04 | U | 1.5406 | 0.9933 | 0.00005 | 0.5272 | 1.169 |
| asymmetric | 1e-04 | LD | 1.7790 | 0.9964 | 0.00006 | 0.7795 | 1.169 |
| collinear | 1e-03 | U | 1.1511 | 0.6213 | 0.00005 | 0.5253 | 1.187 |
| collinear | 1e-03 | LD | 1.3871 | 0.6179 | 0.00005 | 0.7684 | 1.187 |
| collinear | 1e-04 | U | 1.1662 | 0.6088 | 0.00004 | 0.5931 | 1.460 |
| collinear | 1e-04 | LD | 1.7151 | 0.6121 | 0.00003 | 1.1006 | 1.460 |
| contact | 1e-03 | U | 1.0303 | 0.3970 | 0.00005 | 0.5939 | 1.222 |
| contact | 1e-03 | LD | 1.2321 | 0.4001 | 0.00004 | 0.8413 | 1.222 |
| contact | 1e-04 | U | 1.1438 | 0.4073 | 0.00005 | 0.6995 | 1.624 |
| contact | 1e-04 | LD | 1.8468 | 0.4089 | 0.00003 | 1.3647 | 1.624 |
| contact_rotated | 1e-03 | U | 1.1352 | 0.4260 | 0.00004 | 0.6505 | 1.168 |
| contact_rotated | 1e-03 | LD | 1.3498 | 0.4272 | 0.00004 | 0.7995 | 1.168 |
| contact_rotated | 1e-04 | U | 1.2194 | 0.4293 | 0.00003 | 0.7276 | 1.572 |
| contact_rotated | 1e-04 | LD | 1.8309 | 0.4327 | 0.00004 | 1.3595 | 1.572 |
| far | 1e-03 | U | 0.0580 | 0.0244 | 0.00002 | 0.0333 | 1.070 |
| far | 1e-03 | LD | 0.0627 | 0.0255 | 0.00003 | 0.0371 | 1.070 |
| far | 1e-04 | U | 0.0830 | 0.0354 | 0.00003 | 0.0477 | 1.026 |
| far | 1e-04 | LD | 0.0842 | 0.0346 | 0.00003 | 0.0498 | 1.026 |
| large | 1e-03 | U | 1.2472 | 0.4128 | 0.00006 | 0.8280 | 1.383 |
| large | 1e-03 | LD | 1.8206 | 0.4122 | 0.00004 | 1.3829 | 1.383 |
| large | 1e-04 | U | 1.4627 | 0.4320 | 0.00006 | 0.9500 | 2.694 |
| large | 1e-04 | LD | 3.6917 | 0.4239 | 0.00004 | 3.2053 | 2.694 |
| planet | 1e-03 | U | 0.0938 | 0.0456 | 0.00002 | 0.0479 | 1.082 |
| planet | 1e-03 | LD | 0.1004 | 0.0466 | 0.00002 | 0.0538 | 1.082 |
| planet | 1e-04 | U | 0.1505 | 0.0692 | 0.00002 | 0.0808 | 1.082 |
| planet | 1e-04 | LD | 0.1616 | 0.0708 | 0.00004 | 0.0910 | 1.082 |
| regular | 1e-03 | U | 0.1197 | 0.0483 | 0.00003 | 0.0717 | 1.071 |
| regular | 1e-03 | LD | 0.1294 | 0.0484 | 0.00002 | 0.0804 | 1.071 |
| regular | 1e-04 | U | 0.1521 | 0.0487 | 0.00003 | 0.1026 | 1.069 |
| regular | 1e-04 | LD | 0.1634 | 0.0490 | 0.00002 | 0.1136 | 1.069 |
| symmetric | 1e-03 | U | 0.1568 | 0.0685 | 0.00002 | 0.0883 | 1.094 |
| symmetric | 1e-03 | LD | 0.1721 | 0.0685 | 0.00004 | 0.1025 | 1.094 |
| symmetric | 1e-04 | U | 0.1976 | 0.0684 | 0.00004 | 0.1296 | 1.298 |
| symmetric | 1e-04 | LD | 0.2556 | 0.0686 | 0.00002 | 0.1868 | 1.298 |

## 全条件の詳細割合

総サイクルに対する排他的割合。上位4項と未分類率を記す。完全な分類はbreakdown.json/CSV。

| case | rtol | U/LD | samples | 主な内訳 | 未分類・起動 |
|---|---:|---|---:|---|---:|
| asymmetric | 1e-03 | U | 1628 | resultant isolation/complement: 41.2%; angular roots and certification: 23.5%; resultant coefficients: 18.0%; radial quadrature/controller/other: 4.3% | 6.8% |
| asymmetric | 1e-03 | LD | 1619 | resultant isolation/complement: 40.7%; angular roots and certification: 23.0%; resultant coefficients: 16.8%; radial quadrature/controller/other: 5.1% | 4.2% |
| asymmetric | 1e-04 | U | 1430 | resultant isolation/complement: 38.5%; angular roots and certification: 23.1%; resultant coefficients: 17.5%; radial quadrature/controller/other: 5.8% | 8.3% |
| asymmetric | 1e-04 | LD | 1713 | resultant isolation/complement: 32.3%; angular roots and certification: 22.6%; resultant coefficients: 14.2%; angular high precision fallback: 7.7% | 3.5% |
| collinear | 1e-03 | U | 1362 | angular roots and certification: 29.3%; resultant coefficients: 23.5%; resultant isolation/complement: 19.7%; radial quadrature/controller/other: 9.0% | 7.1% |
| collinear | 1e-03 | LD | 1743 | angular roots and certification: 29.4%; resultant coefficients: 17.0%; resultant isolation/complement: 15.6%; angular quadrature/refinement: 12.8% | 3.4% |
| collinear | 1e-04 | U | 1936 | angular roots and certification: 31.4%; resultant coefficients: 20.4%; resultant isolation/complement: 19.6%; radial quadrature/controller/other: 8.2% | 8.0% |
| collinear | 1e-04 | LD | 1964 | angular roots and certification: 25.3%; angular high precision fallback: 13.7%; resultant coefficients: 13.0%; resultant isolation/complement: 11.9% | 1.8% |
| contact | 1e-03 | U | 1791 | angular roots and certification: 37.8%; resultant coefficients: 25.9%; resultant root isolation/proof: 8.7%; resultant isolation/complement: 7.8% | 6.7% |
| contact | 1e-03 | LD | 1571 | angular roots and certification: 34.2%; resultant coefficients: 18.1%; angular quadrature/refinement: 13.6%; radial quadrature/controller/other: 9.2% | 1.3% |
| contact | 1e-04 | U | 1535 | angular roots and certification: 37.6%; resultant coefficients: 23.4%; radial quadrature/controller/other: 10.1%; resultant root isolation/proof: 8.6% | 5.8% |
| contact | 1e-04 | LD | 1638 | angular roots and certification: 27.5%; angular high precision fallback: 15.2%; angular quadrature/refinement: 14.9%; resultant coefficients: 12.4% | 0.9% |
| contact_rotated | 1e-03 | U | 1345 | angular roots and certification: 37.7%; resultant coefficients: 23.2%; resultant isolation/complement: 10.3%; radial quadrature/controller/other: 9.6% | 7.0% |
| contact_rotated | 1e-03 | LD | 1446 | angular roots and certification: 33.2%; resultant coefficients: 19.4%; angular quadrature/refinement: 11.8%; resultant isolation/complement: 9.5% | 1.8% |
| contact_rotated | 1e-04 | U | 1352 | angular roots and certification: 37.2%; resultant coefficients: 21.8%; radial quadrature/controller/other: 11.8%; resultant isolation/complement: 8.2% | 7.1% |
| contact_rotated | 1e-04 | LD | 1442 | angular roots and certification: 28.5%; angular high precision fallback: 14.2%; angular quadrature/refinement: 14.2%; resultant coefficients: 12.2% | 1.7% |
| far | 1e-03 | U | 1618 | angular roots and certification: 33.7%; boundary image continuation: 22.0%; radial quadrature/controller/other: 18.7%; boundary arc enclosure: 10.1% | 0.3% |
| far | 1e-03 | LD | 1521 | angular roots and certification: 31.7%; boundary image continuation: 20.6%; radial quadrature/controller/other: 20.6%; boundary arc enclosure: 9.6% | 0.1% |
| far | 1e-04 | U | 1389 | angular roots and certification: 31.8%; boundary image continuation: 23.1%; radial quadrature/controller/other: 21.4%; boundary arc enclosure: 9.8% | 0.2% |
| far | 1e-04 | LD | 1444 | angular roots and certification: 31.3%; boundary image continuation: 21.9%; radial quadrature/controller/other: 19.4%; boundary arc enclosure: 9.4% | 0.5% |
| large | 1e-03 | U | 1363 | angular roots and certification: 45.6%; resultant coefficients: 18.8%; resultant root isolation/proof: 8.9%; radial quadrature/controller/other: 8.8% | 5.8% |
| large | 1e-03 | LD | 1439 | angular roots and certification: 29.6%; angular quadrature/refinement: 21.5%; resultant coefficients: 13.2%; radial quadrature/controller/other: 9.0% | 0.9% |
| large | 1e-04 | U | 1834 | angular roots and certification: 45.0%; resultant coefficients: 13.2%; radial quadrature/controller/other: 12.8%; angular coefficient cache/filter: 11.3% | 4.3% |
| large | 1e-04 | LD | 2205 | angular high precision fallback: 24.5%; angular quadrature/refinement: 20.0%; angular roots and certification: 16.9%; angular quadrature repair: 13.7% | 0.6% |
| planet | 1e-03 | U | 1375 | angular roots and certification: 33.8%; boundary image continuation: 21.5%; radial quadrature/controller/other: 13.5%; image containment proof: 12.5% | 0.4% |
| planet | 1e-03 | LD | 1796 | angular roots and certification: 31.5%; boundary image continuation: 21.5%; radial quadrature/controller/other: 13.7%; image containment proof: 12.0% | 0.1% |
| planet | 1e-04 | U | 1432 | angular roots and certification: 37.6%; boundary image continuation: 20.6%; radial quadrature/controller/other: 14.3%; image containment proof: 8.8% | 0.1% |
| planet | 1e-04 | LD | 1359 | angular roots and certification: 34.8%; boundary image continuation: 18.6%; radial quadrature/controller/other: 12.6%; image containment proof: 8.8% | 0.1% |
| regular | 1e-03 | U | 1631 | angular roots and certification: 35.6%; radial quadrature/controller/other: 22.7%; boundary image continuation: 20.0%; boundary arc enclosure: 8.3% | 0.1% |
| regular | 1e-03 | LD | 1680 | angular roots and certification: 31.9%; radial quadrature/controller/other: 21.5%; boundary image continuation: 19.9%; boundary arc enclosure: 9.9% | 0.2% |
| regular | 1e-04 | U | 1470 | angular roots and certification: 41.7%; radial quadrature/controller/other: 19.8%; boundary image continuation: 16.7%; boundary arc enclosure: 9.0% | 0.2% |
| regular | 1e-04 | LD | 2113 | angular roots and certification: 41.0%; radial quadrature/controller/other: 19.3%; boundary image continuation: 15.2%; boundary arc enclosure: 7.9% | 0.2% |
| symmetric | 1e-03 | U | 1794 | angular roots and certification: 35.5%; boundary image continuation: 22.9%; radial quadrature/controller/other: 16.8%; boundary arc enclosure: 10.3% | 0.0% |
| symmetric | 1e-03 | LD | 1737 | angular roots and certification: 31.3%; boundary image continuation: 21.3%; radial quadrature/controller/other: 17.2%; boundary arc enclosure: 9.6% | 0.3% |
| symmetric | 1e-04 | U | 1857 | angular roots and certification: 46.5%; radial quadrature/controller/other: 16.7%; boundary image continuation: 16.4%; boundary arc enclosure: 7.5% | 0.2% |
| symmetric | 1e-04 | LD | 1778 | angular roots and certification: 43.6%; radial quadrature/controller/other: 15.0%; boundary image continuation: 14.0%; angular quadrature/refinement: 10.6% | 0.2% |

## 検証と成果物

- 対応した大区分測定4608呼び出しはすべて収束し、保存済みのtight referenceに対して要求相対誤差とreported+reference errorの両条件を満たした。最初の独立大区分1152回も同じ条件をPASS（accuracy.json）。補助カウンタ288点の反復も収束・2回目の値が同条件をPASS。これは保存済み参照との検証であり、独立手法による全面的な正しさの証明ではない。
- 36条件のperf実行でfailed=0。生ログと.dataを保存。初回の異なる微小offsetを使う探索的データは*.exploratory.dataとして保持し、最終結果から除外。
- 数値実装の変更なし。プロファイル専用C++とPython集計のみをこのディレクトリに追加。既存のdirty checkoutを維持。
- paired-stages.json: 時間測定の全呼び出しと値・誤差。summary.json/CSV: 最終条件別一覧。breakdown.json/CSV: 詳細分類。counters.json: 補助カウンタ。provenance.json: 入力と実行コードのハッシュ。profile.log: 収束とチェックサム。SHA256SUMS: 今回の成果物一覧。
- 実行スクリプト: run.py（初回大区分と探索的perf）、profile_matrix.py（同じ8点のperf）、paired_stages.py（U/LDを交互にした最終時間）、analyze.py（分類）、counters.py（補助計数）、report.py（集計）。perfは全て-Nでホームのbuild-id cacheへの書き込みを止めた。再実行時は保存済みrawを上書きしない新しい出力先にスクリプトのPを向ける。
