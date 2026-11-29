import pathlib,json,statistics,hashlib,tarfile,subprocess,difflib
P=pathlib.Path(__file__).resolve().parent;R=P.parents[1]
def read(name):return json.loads((P/name).read_text())
s=read('summary.json');paired=read('paired-stream.json');contact=read('paired-contact-stream.json');cold=read('cold-paired.json');stages=read('stages.json');audit=read('audit.json');matched=read('matched-vbm.json');assert matched['status']=='PASS'
checks={name:read(name)['status'] for name in ['heldout.json','contact-heldout.json','ld-extremes.json','gradient-vbm.json','gradient-lcbinint.json']}
assert all(x=='PASS' for x in checks.values()),checks
assert all(r['failed']==0 and r['above_reported_error']==0 for r in s['rows'] if r['engine']=='algebraic')
assert all('100% tests passed' in (P/f).read_text() for f in ['ctest.log','ctest-debug.log'])
def distribution(report):
 v=[r['median_pair_speedup'] for r in report['rows']];return dict(conditions=len(v),median=statistics.median(v),minimum=min(v),maximum=max(v))
text=['# 接触時の全イベント探索: 分割方向の適応化','', '採用した変更は、保持済みBernstein係数から境界式 F と角度微分 F_t の方向別変化量を求め、箱の分割方向を選ぶこと。固定比4を全領域に使う代わりに、各式をそれぞれ正規化して両方の変化を考慮する。候補選択はdoubleの中点係数によるヒューリスティックで、除外・包含は従来の区間証明で行う。どの分割でも両方の子領域を残す。','', '誤差条件、区間演算、quadへの昇格条件、積分器、gradient専用処理は変更していない。Fluxのキャッシュは追加していない。極端な縦横比での方向制限と、非有限・退化した変化量での固定比fallbackを残す。','', '## Before / after','', 'Baseline: ../triple_tolerance_cost_20261025/kernel.so を kernel-before.so として固定。同じ入力・CPU0・1 worker・atol=0。座標変換・コンパイルは計時外、support構築と積分は計時内。最後の計測時にコンパイルは行っていない。','', '|条件群|条件数|paired speedup中央値|最小|最大|','|---|---:|---:|---:|---:|']
for label,report in [('近傍の異なる座標',paired),('接触・grazing',contact),('毎回新規PreparedRegularSupport',cold)]:
 d=distribution(report);text.append(f"|{label}|{d['conditions']}|{d['median']:.4f}x|{d['minimum']:.4f}x|{d['maximum']:.4f}x|")
text+=['','比率は各条件内の交互測定から計算。1付近の差を確立した改善とは扱わない。Coldのオブジェクト構築・破棄は両方同じく計時外だが、初回seed/support構築は計時内。','', '## 探索の内訳','', '代表接触例の直接探索を100回ずつ計装。以下は1回あたりの件数。計装のclock時間は最終速度比較に使わない。','', '|処理|before|after|','|---|---:|---:|','|探索箱|611|513|','|局所physical証明|14|14|','|Bernstein係数の分割|386|309|','|係数の範囲制限|47|25|','', 'splitにはrestrict内部の分割も含むため、両者の計時を足して費用を配賦しない。単なる箱の総数だけでなく、任意比で係数を作り直す回数が減った。物理式の局所証明がボトルネックだった、という結果ではない。','', '## VBM 3方式との比較','', '同じ8個の異なる近傍座標を2巡し、before/afterとVBM 3方式を回転・反転した順序で評価。各方式16回の中央値、単位ms。Uは一様、LDはlinear u=0.5。準備済みgeometry、5回warmup後。Algebraicのseed/support構築は計時内。','', '|case|profile|rtol|Algebraic|Singlepoly|Multipoly|Nopoly|','|---|---|---:|---:|---:|---:|---:|']
for name in ['regular','contact']:
 for tol in [.001,.0001]:
  for u in [0.,.5]:
   vals=[]
   for engine in ['algebraic','Singlepoly','Multipoly','Nopoly']:
    row=next(r for r in matched['rows'] if r['case']==name and r['limb']==u and r['rtol']==tol and r['engine']==engine);vals.append(f"{row['median_ms']:.4f}")
   text.append('|'+ '|'.join(map(str,[name,'U' if not u else 'LD',tol]+vals))+'|')
text+=['','## 準備と積分の段階別時間','', '|case|u|rtol|before support ms|after support ms|before flux ms|after flux ms|','|---|---:|---:|---:|---:|---:|---:|']
for row in stages['rows']:
 if row['case'] in ['regular','contact']:
  a=row['before_stage_ms'];b=row['after_stage_ms'];text.append(f"|{row['case']}|{row['limb']}|{row['rtol']}|{a[0]+a[1]:.4f}|{b[0]+b[1]:.4f}|{a[2]:.4f}|{b[2]:.4f}|")
text+=['','supportはPreparedRegularSupportと、その内部または後段で行うglobal complement探索を合算して比較する。段階中央値の和は厳密な時刻配賦ではない。','', '## 検証','', f"Native 17/17、Debugで選択したevents/integrator 2/2 PASS。直接入力{len(audit)}条件、主比較のAlgebraic 576評価、未使用regular 72条件、接触48条件、LD端点16条件、2種類の公開パラメータ規約で有限差分40チェックがPASS。値だけのAPIはparameter_derivative_evaluations=0を保持。",'', '新しい回帰テストは、接触前後でイベント数が10→12に変わる例を含む。イベント間の各区間について3点で独立の全角度根探索を行い、根数が変わらないことを調べる。主比較は要求rtolと、推定誤差+参照値の推定誤差の両方を確認した。','', '高精度参照は以前のalgebraic実装系列であり、独立な物理的真値とは位置づけない。VBM 3方式も併記し、数値差だけで一方が正しいとは判断しない。以前と同じ対称LD点のNopoly非有限値16件はrawから除外していない。','', '## 採用しなかった試作','', '* AVX2による係数分割: 約32万組の区間係数がbitwise一致したが、接触全体では約3.5%遅くなった。productionに含めない。','* 広い箱でのphysical包含証明とNewton候補によるgate: 追加証明費用に見合う分割削減が得られず、productionに含めない。','* 固定比の変更だけ: 速い例と遅い例が分かれるため採用しない。aspect*.jsonに保持。','* Krawczyk縮小領域の直接physical証明: 再構築を省ける回数が少なく、分割適応だけとの直接ablationで中央値約2%遅い。productionに含めない。','', '## 残る課題と再現','', '接触・一様でSinglepoly並みという目標は未達。今回の変更は現行二変数探索の無駄を減らすもので、binaryの一次元support計画に相当するアルゴリズムへ置き換えたわけではない。','', 'verify-final.shをcheckout rootから実行する。native buildはbuild-native.logの構成を使用。kernel-build.sh / build-point.shは直接一点の計測器を作る。試作・負の結果を残し、最終結果は*-final.log、paired-stream.json、paired-contact-stream.json、cold-paired.json、stages.json。matched_vbm.pyは方式を順番に回す追加比較。source archiveとSHA256SUMSにコード・入力・バイナリ・結果の識別を保存した。既存dirty作業を保持し、commit/push/worktree作成はしていない。']
(P/'REPORT.md').write_text('\n'.join(text)+'\n')
checks.update(matched_fresh_algebraic_calls=sum(r['count'] for r in matched['rows'] if r['engine']=='algebraic'),matched_fresh_vbm_failures=[r for r in matched['rows'] if r['engine'] in ['Singlepoly','Multipoly','Nopoly'] and (r['nonfinite'] or r['above_requested'])],native='17/17 PASS',debug_selected='2/2 PASS',direct_inputs=len(audit),algebraic_main_calls=576,known_nopoly_nonfinite=16)
(P/'final-checks.json').write_text(json.dumps(checks,indent=2)+'\n')
source_files=[]
with tarfile.open(P.parent/'triple_seeded_coverage_20261025/final-source.tar.gz') as before:
 source_files=[m.name for m in before.getmembers() if m.isfile() and (R/m.name).is_file()]
for name in ['tests/triple_algebraic/test_events.cpp']:
 if name not in source_files:source_files.append(name)
with tarfile.open(P/'final-source.tar.gz','w:gz') as out:
 for name in source_files:out.add(R/name,arcname=name)
provenance=dict(checkout=str(R),branch=subprocess.check_output(['git','branch','--show-current'],cwd=R,text=True).strip(),head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),baseline='triple_tolerance_cost_20261025/kernel.so',source_sha256={name:hashlib.sha256((R/name).read_bytes()).hexdigest() for name in source_files},speedup={label:distribution(report) for label,report in [('nearby',paired),('contact',contact),('cold',cold)]})
(P/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
with (P/'SHA256SUMS').open('w') as out:
 for f in sorted(P.rglob('*')):
  if f.is_file() and not f.is_symlink() and f.name not in ['SHA256SUMS','hash-check.log','finalize.log']:
   out.write(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f.relative_to(P))+'\n')
print('\n'.join(text[:20]))
