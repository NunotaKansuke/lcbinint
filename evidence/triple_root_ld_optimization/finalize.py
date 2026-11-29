import pathlib,json,hashlib,difflib,tarfile,subprocess,csv,statistics
P=pathlib.Path(__file__).resolve().parent;root=P.parents[1]
def read(n):return json.load(open(P/n))
paired=read('paired-stream.json');contact=read('paired-contact-stream.json');vbm=read('matched-vbm.json');stages=read('stages.json')
assert all(x['status']=='PASS' for x in [paired,contact,vbm,stages])
checks={n:read(n)['status'] for n in ['saved-heldout.json','ld-extremes.json','public-values.json','gradient-vbm.json','gradient-lcbinint.json']};assert all(v=='PASS' for v in checks.values())
assert '100% tests passed' in (P/'native-tests-final.log').read_text()
assert '100% tests passed' in (P/'debug-tests.log').read_text()
assert 'PASS:' in (P/'public-test-final.log').read_text()
audit=read('audit.json');assert len(audit)==324 and all(r['value']['converged'] and r['relative_error']<=r['rtol'] for r in audit)
paths=[root/'src/lcbinint/magnification/algebraic_boundary/triple'/n for n in ['physical_jet.hpp','local_precision.hpp','radius_terms.hpp']]+[root/'tests/triple_algebraic'/n for n in ['test_radius.cpp','test_physical.cpp']]
patch=''
for f in paths:patch+=''.join(difflib.unified_diff((P/(f.name+'.before')).read_text().splitlines(True),f.read_text().splitlines(True),fromfile='a/'+str(f.relative_to(root)),tofile='b/'+str(f.relative_to(root))))
(P/'source.patch').write_text(patch)
with tarfile.open(P/'final-source.tar.gz','w:gz') as t:
 for f in sorted((root/'src/lcbinint/magnification/algebraic_boundary/triple').glob('*.hpp')):t.add(f,arcname=str(f.relative_to(root)))
 for f in paths[-2:]:t.add(f,arcname=str(f.relative_to(root)))
cold=read('cold-paired.json');assert cold['status']=='PASS'
checks.update(cold_conditions=len(cold['rows']),cold_faster=sum(r['median_pair_speedup']>1 for r in cold['rows']),status='PASS',native_tests=21,debug_tests=3,point_audit=324,heldout=len(read('saved-heldout.json')['rows']),ld_extremes=len(read('ld-extremes.json')['rows']),public_values=len(read('public-values.json')['rows']),nearby_conditions=len(paired['rows']),contact_conditions=len(contact['rows']),nearby_faster=sum(r['median_pair_speedup']>1 for r in paired['rows']),contact_faster=contact['faster_conditions'],max_point_requested_error_fraction=max(r['relative_error']/r['rtol'] for r in audit))
(P/'checks.json').write_text(json.dumps(checks,indent=2)+'\n')
prov=dict(git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),branch=subprocess.check_output(['git','branch','--show-current'],cwd=root,text=True).strip(),host='rogue1',cpu='Intel Xeon Gold 6530, CPU0',workers=1,rtol=[.001,.0001],atol=0,limb=[0.,.5],timing='point kernel, geometry transform and Python dispatch excluded; no compilation concurrent with timing; balanced before/after',baseline='triple_uniform_profile accepted final kernel copied before edits',baseline_source_archive_sha256=hashlib.sha256((P.parent/'triple_uniform_profile/final-source.tar.gz').read_bytes()).hexdigest(),files={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},binaries={n:hashlib.sha256((P/n).read_bytes()).hexdigest() for n in ['kernel.so','kernel-before.so','point-final','point-before']},extension_sha256=hashlib.sha256(next((root/'build-triple-native/lcbinint').glob('_lcbinint*.so')).read_bytes()).hexdigest(),conditions_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (P/'conditions').glob('*-algebraic-*.json')},references_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (P/'references').glob('*.json')})
prov['compiler']=subprocess.check_output(['/usr/bin/c++','--version'],text=True).splitlines()[0]
prov['compile_flags']='-O3 -DNDEBUG -std=c++17 -fno-fast-math -ffp-contract=off; kernel -DSTAGE_SEED_COUNTERS'
prov['vbm_library_sha256']=hashlib.sha256(pathlib.Path('/home/nunota/.miniconda3/envs/myenv/lib/python3.10/site-packages/VBMicrolensing/VBMicrolensing.so').read_bytes()).hexdigest()
(P/'provenance.json').write_text(json.dumps(prov,indent=2)+'\n')
with (P/'comparison.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['case','limb','rtol','engine','median_ms','nonfinite','above_requested','annuli'])
 for r in vbm['rows']:w.writerow([r[k] for k in ['case','limb','rtol','engine','median_ms','nonfinite','above_requested','annuli']])
report='''# Triple algebraic: root proof and difficult LD optimization

## 採用した変更

- `physical_jet.hpp`: 実数倍を汎用複素数積から直接の成分倍へ変更。chartの符号反転は±1の区間積から正確な単項符号反転へ変更。根数、符号変化、包含、幅、重複排除の証明条件は維持。一様とLD、および微分経路が使う共通の物理区間演算に適用した。
- `radius_terms.hpp`: 値だけの修復では、実際に高精度サンプルが必要になるarcの端点だけ高精度で解く。半径ごとにimmutableな高精度ValueRayを遅延作成し、endpoint/sampleで共有。修復のquad sin/cosをsincosqにまとめ、piを共有。
- `local_precision.hpp`: 固定半径の主レンズ項、promote済みのレンズ・質量・source・rho²を保持し、quad評価で再構築しない。実数質量との積とiによる回転を成分演算で計算し、ソフトウェアquadのゼロとの積を省く。一般評価式とパラメータ微分は維持し、endpoint Newtonの停止処理のみ共有。
- 既存の二重精度のsample判定、高精度へのフォールバック条件、endpoint Newtonの閾値・反復数、積分許容誤差は維持。計算済みサンプル・修復キャッシュ・他の半径の計算を保持する。

## 採用しなかった試行

修復の固定的なphi/arc幅判定を通常積分のsample誤差判定で置き換える案は、保存参照との精度条件を通過したが、large LDでquad昇格が増えた（ある近傍点44→100）。全体改善を削ったため除外した。追加roundoff ledgerを含む試行コードとrawは`rejected-budget/`に保存。`step1-*`と`step3/`は中間版であり、以下の最終結果とは混ぜない。

## 比較条件

直接一点積分。rtol=1e-3/1e-4、atol=0、Uと線形LD(u=.5)。CPU0、数値workerは常に1つ。C++ steady_clockでprepare+support+integrationを測り、座標変換、Python dispatch、I/O、geometry constructorは除く。ビルドと本測定は同時に動かしていない。

近傍36条件では9回warmup後、同じ8点を4巡し32の対応ペアを順序反転して比較。接触/grazing64条件は各同じ固定点、5回warmup後32対応ペア。geometry準備オブジェクトは永続。効果は各ペアのbefore/after比の中央値で示し、各時間の中央値同士の比と取り違えない。異なる測定時刻の絶対時間は周波数変動があるため速度改善率に使わない。小さな数%の差には測定揺らぎが含まれる。

VBMはSinglepoly/Multipoly/Nopolyを明示指定。各method同じ入力を8点×2巡、5回warmup、エンジン順序を回転・反転。Tol=0、RelTol=要求値、MultiMag(U)/MultiMagDark(LD)、a1=uを設定。annuliと非有限値、保存tight referenceに対する要求誤差超過を記録。失敗を取り除いた速度の主張はしない。VBMとの一致を正解の証拠として扱わない。

## 近傍点を動かした全36条件

時間ms、32ペア。短縮率=1-1/median(before/after)。

|case|profile|rtol|before ms|after ms|paired speedup|時間短縮|
|---|---|---:|---:|---:|---:|---:|
'''
for r in paired['rows']:report+=f"|{r['case']}|{'U' if r['limb']==0 else 'LD'}|{r['rtol']:.0e}|{r['before_ms']:.4f}|{r['after_ms']:.4f}|{r['median_pair_speedup']:.4f}x|{100*(1-1/r['median_pair_speedup']):.1f}%|\n"
report+='\n## 接触・grazing固定点の全64条件\n\n|case|profile|rtol|before ms|after ms|paired speedup|\n|---|---|---:|---:|---:|---:|\n'
for r in contact['rows']:report+=f"|{r['case']}|{'U' if r['limb']==0 else 'LD'}|{r['rtol']:.0e}|{r['before_ms']:.4f}|{r['after_ms']:.4f}|{r['median_pair_speedup']:.4f}x|\n"
report+='\n## コールド呼び出し\n\n各呼び出しでPreparedRegularSupportを新規作成。構築・破棄自体は両方のタイマー外、初回のseed/証明/係数構築は中。16対応ペア。\n\n|case|profile|rtol|before ms|after ms|paired speedup|\n|---|---|---:|---:|---:|---:|\n'
for r in cold['rows']:report+=f"|{r['case']}|{'U' if r['limb']==0 else 'LD'}|{r['rtol']:.0e}|{r['before_ms']:.4f}|{r['after_ms']:.4f}|{r['median_pair_speedup']:.4f}x|\n"
repeat=read('cold-repeat.json');assert repeat['status']=='PASS'
report+='\n初回cold測定は29/36条件で改善し、最小speedupは0.9776x。regular U / rtol=1e-4の懸念を128対応ペアで再測定した結果: '+str(repeat['rows'][0])+'。初回結果も保持する。\n'
report+='\n## 同一入力でのVBM比較（全36条件）\n\n各16回の中央値ms。セルは時間（非有限数、要求誤差超過数）。いずれかに失敗がある場合も数を残す。\n\n|case|profile|rtol|algebraic|Singlepoly|Multipoly|Nopoly|\n|---|---|---:|---:|---:|---:|---:|\n'
for r in paired['rows']:
 key=(r['case'],r['limb'],r['rtol']);vs=[next(v for v in vbm['rows'] if (v['case'],v['limb'],v['rtol'],v['engine'])==(*key,e)) for e in ['algebraic','Singlepoly','Multipoly','Nopoly']]
 cells=[f"{v['median_ms']:.4f} ({v['nonfinite']},{v['above_requested']})" if v['median_ms'] is not None else f"NA ({v['nonfinite']},{v['above_requested']})" for v in vs]
 report+=f"|{r['case']}|{'U' if r['limb']==0 else 'LD'}|{r['rtol']:.0e}|"+'|'.join(cells)+'|\n'
report+='\n## 検証と残る部分\n\n'+json.dumps(checks,ensure_ascii=False,indent=2)+'\n\n'
report+='''ネイティブ21テスト、Debugのphysical/radius/magnitude 3テスト、promoteした独立generic jetとの区間corner比較、元の3レンズquad式とのValueRay値・接線比較、修復と独立角度積分の比較を通過。public値経路では微分評価数0を確認。10パラメータ×2差分刻み×2パラメータ規約の微分チェックも通過。保存済みtight referenceを再利用し、要求誤差とreported+reference errorの両条件を確認した。これは保存参照との検証であり、独立手法による全面的な正しさの認定ではない。

`stages.json`は別の16ペア測定で準備/追加全域探索/積分の時間を保存する。各区間の中央値の和は全体中央値と一致しない。接触のresultantや未解決領域の証明を準備に含む。通常の角度根・証明と難しいLDの端点・修復は依然として費用が残る。今回の全ケースで30%短縮を達成したという結果ではない。

`audit.json`のnodes/quad/continued_radii等で work の変化も追える。quadサンプル数にendpoint Newtonの全演算は含まれない。今回の主な改善は、必要な仕事の再利用と各評価の費用削減。

source.patchは今回の5ファイルだけの差分。final-source.tar.gz/provenance.json/SHA256SUMSと全raw JSON、ビルド・テストログを保存。既存のdirty checkoutを維持し、commit/pushや新しいworktree作成は実施していない。
'''
(P/'REPORT.md').write_text(report)
with (P/'SHA256SUMS').open('w') as out:
 for f in sorted(P.iterdir()):
  if f.is_file() and f.name not in ['SHA256SUMS','hash-check.log']:out.write(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name+'\n')
print(checks)
