import pathlib,json,hashlib,subprocess,difflib,tarfile,csv,statistics
P=pathlib.Path(__file__).resolve().parent;root=P.parents[1]
def read(n):return json.load(open(P/n))
audit=read('audit.json');stream=read('paired-stream.json');contact=read('paired-contact-stream.json');profiles=read('paired-profiles.json');vbm=read('matched-vbm.json');cold=read('cold-paired.json');repeat=read('repeat-normal.json');gap=read('gap-summary.json')
for x in [stream,contact,profiles,vbm,cold,repeat,read('stages.json'),read('saved-heldout.json'),read('ld-extremes.json'),read('public-values.json'),read('gradient-vbm.json'),read('gradient-lcbinint.json')]:assert x['status']=='PASS'
assert len(audit)==324 and all(r['value']['converged'] and r['relative_error']<=r['rtol'] for r in audit)
assert '100% tests passed' in (P/'native-tests.log').read_text() and '100% tests passed' in (P/'debug-tests.log').read_text()
assert '3480 coefficient' in (P/'coefficient-parity.log').read_text()
assert abs(gap['gap']-(gap['support']+gap['fallback']+gap['flux_minus_Singlepoly']))<1e-10
paths=[root/'src/lcbinint/magnification/algebraic_boundary/triple'/n for n in ['support_resultant.hpp','regular_support.hpp','projected_radial_events.hpp','integrator.hpp']]+[root/'tests/triple_algebraic/test_regular.cpp']
patch=''
for f in paths:patch+=''.join(difflib.unified_diff((P/(f.name+'.before')).read_text().splitlines(True),f.read_text().splitlines(True),fromfile='a/'+str(f.relative_to(root)),tofile='b/'+str(f.relative_to(root))))
(P/'source.patch').write_text(patch)
with tarfile.open(P/'final-source.tar.gz','w:gz') as t:
 for f in sorted((root/'src/lcbinint/magnification/algebraic_boundary/triple').glob('*.hpp')):t.add(f,arcname=str(f.relative_to(root)))
 t.add(paths[-1],arcname=str(paths[-1].relative_to(root)))
checks=dict(status='PASS',native_tests=21,debug_tests=2,coefficient_centre_and_radius_parity=3480,direct_point_conditions=len(audit),nearby_conditions=len(stream['rows']),contact_grazing_conditions=len(contact['rows']),cold_conditions=len(cold['rows']),heldout=len(read('saved-heldout.json')['rows']),ld_extremes=len(read('ld-extremes.json')['rows']),public_values=len(read('public-values.json')['rows']),gradient_finite_difference_comparisons=40,max_requested_error_fraction=max(r['relative_error']/r['rtol'] for r in audit),vbm_nonfinite={e:sum(r['nonfinite'] for r in vbm['rows'] if r['engine']==e) for e in ['Singlepoly','Multipoly','Nopoly']},vbm_above_requested={e:sum(r['above_requested'] for r in vbm['rows'] if r['engine']==e) for e in ['Singlepoly','Multipoly','Nopoly']})
(P/'checks.json').write_text(json.dumps(checks,indent=2)+'\n')
prov=dict(branch=subprocess.check_output(['git','branch','--show-current'],cwd=root,text=True).strip(),head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),host='rogue1 / Intel Xeon Gold 6530',cpu=0,active_numerical_workers=1,compiler=subprocess.check_output(['/usr/bin/c++','--version'],text=True).splitlines()[0],flags='-O3 -DNDEBUG -std=c++17 -fno-fast-math -ffp-contract=off; STAGE_SEED_COUNTERS for shared kernel',timing='C++ point prepare+support+integration, exclude geometry transform/constructor, Python dispatch and I/O; no compilation concurrent with final timing',baseline='triple_root_ld_optimization final kernel copied before source edits',source_files={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},binaries={n:hashlib.sha256((P/n).read_bytes()).hexdigest() for n in ['kernel.so','kernel-before.so','point-final','point-before']},extension_sha256=hashlib.sha256(next((root/'build-triple-native/lcbinint').glob('_lcbinint*.so')).read_bytes()).hexdigest(),baseline_source_archive_sha256=hashlib.sha256((P.parent/'triple_root_ld_optimization/final-source.tar.gz').read_bytes()).hexdigest(),vbm_library_sha256=hashlib.sha256(pathlib.Path('/home/nunota/.miniconda3/envs/myenv/lib/python3.10/site-packages/VBMicrolensing/VBMicrolensing.so').read_bytes()).hexdigest(),input_hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (P/'conditions').glob('*-algebraic-*.json')},reference_hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (P/'references').glob('*.json')})
(P/'provenance.json').write_text(json.dumps(prov,indent=2)+'\n')
with (P/'comparison.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['case','limb','rtol','engine','median_ms','nonfinite','above_requested','annuli'])
 for r in vbm['rows']:w.writerow([r[k] for k in ['case','limb','rtol','engine','median_ms','nonfinite','above_requested','annuli']])
report='''# 接触・largeのLDと、一様接触のSinglepolyとの差

## 結果と測定範囲

要求rtol=1e-3/1e-4、atol=0の直接一点積分。9ケース×U/LD(u=.5)を変更前後で比較。以下は前回採用版(triple_root_ld_optimization)からの差。以前の報告の絶対msと今回のmsを引いて改善率を計算していない。

U/LDの倍率は同じ座標で4エンジン（U-before/U-after/LD-before/LD-after）を交互に回す専用測定を行った。centreは同一点、nearbyは中心から0.3rhoの8点を4巡。各32の対応比較、9回warmup、CPU0、数値workerは常に1つ。ビルドと本測定の重複なし。比は対応した呼び出しの比の中央値であり、時間の中央値同士の比とは異なる。

|case|rtol|入力|変更前LD/U|変更後LD/U|U時間短縮|LD時間短縮|
|---|---:|---|---:|---:|---:|---:|
'''
for r in profiles['rows']:report+=f"|{r['case']}|{r['rtol']:.0e}|{r['kind']}|{r['before_ld_over_u']:.3f}|{r['after_ld_over_u']:.3f}|{100*(1-1/r['uniform_speedup']):.1f}%|{100*(1-1/r['ld_speedup']):.1f}%|\n"
report+='''
接触のLD/Uは今回の対応測定では約1.2–1.5倍で、largeは特にrtol=1e-4で大きい。large中心点のLDは約3割短縮したが、依然としてUの約3倍残る。nearbyでも改善を確認しており、同一点の結果キャッシュによる速度値ではない。磁束・積分結果のキャッシュは導入していない。

## 採用した実装

1. **接触のイベント位置を次のqueryの候補として保持。** 同じレンズidentity、同じrho、source移動<=.75rhoのときだけ前回の位置を候補として使う。各resultant root cellに近いものを最大2つ試し、失敗したら既存のdegree-five proposal solverへ進む。毎queryでresultantの全域完全性と現在の物理区間包含を再検証する。前回のproofやfluxを流用しない。レンズ変更で候補を無効化し、更新は接触経路のみに限定。中心のcontact反復ではdegree-five求根12回→0回を確認。
2. **難しいLDの内側誤差予算を調整。** loose valueかつresultant経由のLDだけ、局所relative budgetを要求rtolの.05倍から.4倍に変更。通常・strict・gradientは従来のまま。全体のrequested tolerance、weighted error estimate、difference safety、detail floor、global acceptance gateは維持。高い角度ceilingで予算を段階的に厳しくする機構と、既存sample/他の半径の再利用も維持。これは内側の過剰求積を減らす配分であり、最終rtolを緩める変更ではない。
3. **resultant前段の配列を実際の次数へ縮小。** QのR²次数は4以下、Bezout積は8以下なので複素Polyは29係数から9係数へ。実数determinantは従来の29係数。変換で参照するindexもweight+valuationの構造から8以下。120形状の3,480係数で、元実装と中心値・誤差半径が完全一致。単独で大きな一点速度改善は確認できていないため、主な速度改善の原因とは数えていない。

微分特有の処理はvalue-only経路へ追加していない。直接値とpublic値のparameter derivative evaluations=0を確認した。

## 一様接触のSinglepolyとの差の分解

contact / U / rtol=1e-3で、同じ8座標×8巡、5エンジンの順を回転・反転して測定。ここだけは加算できる**平均ms**を使う。algebraicのstage時計の追加は境界のsteady_clock呼び出しのみで、solver計算は同じ。

'''
for k in ['support','fallback','flux','algebraic','Singlepoly','gap','flux_minus_Singlepoly']:report+=f"- {k}: {gap[k]:.6f} ms\n"
report+='''
平均gap = support + fallback + (flux - Singlepoly)という同じ比較枠での分解が成り立つ。今回、積分部分だけの費用はSinglepoly全体に近く、差の大半が完全性証明を含む準備に残った。イベント候補の再利用だけでこの固定費全体が消えたとは言えない。一様接触1e-3でSinglepolyとの差を解消したという結果ではない。

## 不採用の試行

- 角度level4から修復へ入る案: contact/large LDの時間が増えたため不採用。`rejected-early-repair/`。
- arcごとに独立した求積次数を持つ案: 複雑さに見合う改善なし。`arc-trial/`。
- 実・複素係数convolutionの誤差をまとめる案: 全体速度の改善を確認できず、接触で悪化した版もあった。丸め誤差の扱いは元に戻した。`real-block-budget/`, `rejected-full-block/`。
- 中央のoccupancy witnessから一様の自動endpoint予算を使う案: 一様接触の明確な改善なし。`witness-budget02/`。
- support係数をbinary64だけで作る案: previewで物理fallbackのbox数がcontact 442、large 546まで増え、遅くなった。元のhardware long-double係数を保持。`rejected-double-coefficients/`, `double-coefficient-preview.json`。

## 全36条件のbefore/after

32対応ペア、9回warmup。同じnearby8座標を4巡。速度比=median(before/after)。数%の差には測定揺らぎがある。通常系の追試はrepeat-normal.json（128対応ペア）に別保存し、初回を消していない。

|case|profile|rtol|before ms|after ms|paired speedup|
|---|---|---:|---:|---:|---:|
'''
for r in stream['rows']:report+=f"|{r['case']}|{'U' if r['limb']==0 else 'LD'}|{r['rtol']:.0e}|{r['before_ms']:.4f}|{r['after_ms']:.4f}|{r['median_pair_speedup']:.4f}x|\n"
report+='\n## VBM Singlepoly / Multipoly / Nopoly（全36条件）\n\n同じnearby8点×2巡、5回warmup、5エンジンの順を回転・反転。Tol=0、RelTol=要求値、MultiMag(U)/MultiMagDark(LD)、a1=uを設定。geometryは永続。時間はms中央値。セルの括弧は非有限数/要求誤差超過数。各methodのannuliはcomparison.csvとrawに保存。VBM一致を正解認定には使っていない。\n\n|case|profile|rtol|algebraic|Singlepoly|Multipoly|Nopoly|\n|---|---|---:|---:|---:|---:|---:|\n'
for r in stream['rows']:
 vals=[next(v for v in vbm['rows'] if (v['case'],v['limb'],v['rtol'],v['engine'])==(r['case'],r['limb'],r['rtol'],e)) for e in ['algebraic','Singlepoly','Multipoly','Nopoly']]
 report+=f"|{r['case']}|{'U' if r['limb']==0 else 'LD'}|{r['rtol']:.0e}|"+'|'.join(f"{v['median_ms']:.4f} ({v['nonfinite']}/{v['above_requested']})" if v['median_ms'] is not None else f"NA ({v['nonfinite']}/{v['above_requested']})" for v in vals)+'|\n'
report+='\n## 全64接触/grazing固定点\n\n5回warmup後32対応ペア。失敗・遅くなった条件も保持。\n\n|case|profile|rtol|before ms|after ms|paired speedup|\n|---|---|---:|---:|---:|---:|\n'
for r in contact['rows']:report+=f"|{r['case']}|{'U' if r['limb']==0 else 'LD'}|{r['rtol']:.0e}|{r['before_ms']:.4f}|{r['after_ms']:.4f}|{r['median_pair_speedup']:.4f}x|\n"
report+='\n## 検証・保存物\n\n'+json.dumps(checks,ensure_ascii=False,indent=2)+'\n\n'
report+='''保存済みtight referenceに対して、要求相対誤差とreported+reference errorの両条件を確認。LD極端値はu=0,1を16のcontact/large/collinear/rotated/grazing入力で確認し、u=1参照は正規化前fluxの厳密な線形性からtight U/u=.5参照と誤差を合成した。独立手法による全面的な正しさの認定ではない。

- `paired-profiles.json`: U/LDを同じ入力で対応させた全呼び出し。
- `gap-stages.json`, `gap-summary.json`: Singlepolyとの差の加算可能な分解。
- `audit.json`, `saved-heldout.json`, `ld-extremes.json`, `public-values.json`: 値・誤差・仕事量。
- `paired-stream.json`, `paired-contact-stream.json`, `cold-paired.json`: 全before/after生データ。coldは毎回新しいPreparedRegularSupport、constructor/destructorはタイマー外、初回seed/証明/係数構築は中。
- `stages.json`: 別の16対応ペアでの大区分。各区間の中央値の和は全体中央値と一致しない。
- `gradient-*.json`: 10パラメータ×2刻み×2パラメータ規約の差分比較。
- `source.patch`: 今回の5ファイルだけの差分。`final-source.tar.gz`, `provenance.json`, `SHA256SUMS`: source・バイナリ・入力の同定。

通常のU/LD、strict、gradientの最適化済み経路を保ち、接触だけを対象とした変更に絞った。既存のdirty checkoutを保持。commit/push、新しいworktreeは作成していない。
'''
report=report.replace('磁束','光度')
(P/'REPORT.md').write_text(report)
with (P/'SHA256SUMS').open('w') as out:
 for f in sorted(P.iterdir()):
  if f.is_file() and f.name not in ['SHA256SUMS','hash-check.log']:out.write(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name+'\n')
print(checks)
