import pathlib,json,csv,statistics,hashlib,subprocess
P=pathlib.Path(__file__).resolve().parent;B=P.parent/'triple_uniform_profile'
D=json.load(open(P/'breakdown.json'));S=json.load(open(P/'paired-stages.json'));C=json.load(open(P/'counters.json'));out=[]
for r in S['rows']:
 p=next(v['profile'] for v in D['rows'] if (v['case'],v['limb'],v['rtol'])==(r['case'],r['limb'],r['rtol']))
 cs=[v['repeat'] for v in C['rows'] if (v['case'],v['limb'],v['rtol'])==(r['case'],r['limb'],r['rtol'])]
 r=dict(r,profile=p,counter_medians={k:statistics.median(v[k] for v in cs) for k in ['nodes','quad','continued_radii','global_radii','boxes','resultant_nodes','resultant_events','resultant_solves']},projection_cap_hits=sum(v['resultant_nodes']==256 for v in cs));out.append(r)
(P/'summary.json').write_text(json.dumps(dict(status='PASS',rows=out),indent=2)+'\n')
with (P/'summary.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['case','rtol','limb','median_ms','mean_ms','support_median_ms','fallback_median_ms','flux_median_ms','support_mean_ms','fallback_mean_ms','flux_mean_ms','paired_LD_over_U','profile_samples','unassigned_percent'])
 for r in out:w.writerow([r['case'],r['rtol'],r['limb'],r['median_ms'],r['mean_ms'],*r['stage_median_ms'],*r['stage_mean_ms'],r['median_paired_ld_ratio'],r['profile']['samples'],r['profile']['categories_percent']['unassigned/startup']])
text='''# Triple algebraic: 時間の内訳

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
'''
for r in out:text+=f"| {r['case']} | {r['rtol']:.0e} | {'U' if r['limb']==0 else 'LD'} | {r['median_ms']:.4f} | {r['stage_median_ms'][0]:.4f} | {r['stage_median_ms'][1]:.5f} | {r['stage_median_ms'][2]:.4f} | {r['median_paired_ld_ratio']:.3f} |\n"
text+='\n## 全条件の詳細割合\n\n総サイクルに対する排他的割合。上位4項と未分類率を記す。完全な分類はbreakdown.json/CSV。\n\n| case | rtol | U/LD | samples | 主な内訳 | 未分類・起動 |\n|---|---:|---|---:|---|---:|\n'
for r in out:
 p=r['profile'];top=sorted(((k,v) for k,v in p['categories_percent'].items() if k!='unassigned/startup'),key=lambda kv:-kv[1])[:4]
 text+=f"| {r['case']} | {r['rtol']:.0e} | {'U' if r['limb']==0 else 'LD'} | {p['samples']} | "+'; '.join(f'{k}: {v:.1f}%' for k,v in top)+f" | {p['categories_percent']['unassigned/startup']:.1f}% |\n"
text+='''
## 検証と成果物

- 対応した大区分測定4608呼び出しはすべて収束し、保存済みのtight referenceに対して要求相対誤差とreported+reference errorの両条件を満たした。最初の独立大区分1152回も同じ条件をPASS（accuracy.json）。補助カウンタ288点の反復も収束・2回目の値が同条件をPASS。これは保存済み参照との検証であり、独立手法による全面的な正しさの証明ではない。
- 36条件のperf実行でfailed=0。生ログと.dataを保存。初回の異なる微小offsetを使う探索的データは*.exploratory.dataとして保持し、最終結果から除外。
- 数値実装の変更なし。プロファイル専用C++とPython集計のみをこのディレクトリに追加。既存のdirty checkoutを維持。
- paired-stages.json: 時間測定の全呼び出しと値・誤差。summary.json/CSV: 最終条件別一覧。breakdown.json/CSV: 詳細分類。counters.json: 補助カウンタ。provenance.json: 入力と実行コードのハッシュ。profile.log: 収束とチェックサム。SHA256SUMS: 今回の成果物一覧。
- 実行スクリプト: run.py（初回大区分と探索的perf）、profile_matrix.py（同じ8点のperf）、paired_stages.py（U/LDを交互にした最終時間）、analyze.py（分類）、counters.py（補助計数）、report.py（集計）。perfは全て-Nでホームのbuild-id cacheへの書き込みを止めた。再実行時は保存済みrawを上書きしない新しい出力先にスクリプトのPを向ける。
'''
(P/'REPORT.md').write_text(text)
prov=json.load(open(P/'provenance.json'));prov['git_head']=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip();prov['git_branch']=subprocess.check_output(['git','branch','--show-current'],text=True).strip();prov['final_timing']='paired_stages.py; 128 calls per condition, balanced U/LD order';prov['profile_call_count']=sum(r['profile_calls']+9 for r in D['rows']);prov['source_files']={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in pathlib.Path('src/lcbinint/magnification/algebraic_boundary/triple').glob('*.hpp')};prov['dependencies']={str(B/x):hashlib.sha256((B/x).read_bytes()).hexdigest() for x in ['kernel.so','point-final','stages.py']};conditions=[json.loads(f.read_text()) for f in (B/'conditions').glob('*-algebraic-*.json')];(P/'conditions.json').write_text(json.dumps(conditions,indent=2)+'\n');prov['references']={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in (B/'references').glob('*.json')};(P/'provenance.json').write_text(json.dumps(prov,indent=2)+'\n')
