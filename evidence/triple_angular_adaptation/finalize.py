import pathlib,json,statistics,hashlib,tarfile,subprocess,difflib
P=pathlib.Path(__file__).resolve().parent;R=P.parents[1]
def read(n):return json.loads((P/n).read_text())
def distribution(q):
 v=[r['median_pair_speedup'] for r in q['rows']];return dict(conditions=len(v),median=statistics.median(v),minimum=min(v),maximum=max(v))
matched=read('matched-vbm.json');assert matched['status']=='PASS'
checks={n:read(n)['status'] for n in ['heldout.json','contact-heldout.json','ld-extremes.json','gradient-vbm.json','gradient-lcbinint.json']};assert all(v=='PASS' for v in checks.values())
s=read('summary.json');assert all(r['failed']==0 and r['above_reported_error']==0 for r in s['rows'] if r['engine']=='algebraic')
assert all('100% tests passed' in (P/f).read_text() for f in ['ctest-final.log','ctest-debug.log'])
reports={label:read(n) for label,n in [('nearby','paired-stream.json'),('contact','paired-contact-stream.json'),('cold','cold-paired.json')]}
t=['# Triple: LD角度積分の局所適応と半径内の共通計算','', '角度積分の精度を半径ごとに選び、十分な半径で追加サンプルを止める。固定半径のprimary/source共通量を再利用するvalue評価も採用。根のsecant予測、近接根ペア予測、tan半角による四次式の角度積分は試したが採用しなかった。[ALGORITHM.md](ALGORITHM.md)に採否理由を保存。','', 'Baselineは直前のtriple_radial_projection_20261025/kernel.so。同じ入力、CPU0、数値worker1、atol=0、準備済みgeometry。support構築と積分は計時内、コンパイルは計時外。最終計測中のビルドなし。','', '|条件群|条件数|paired speedup中央値|最小|最大|','|---|---:|---:|---:|---:|']
for label,q in reports.items():
 d=distribution(q);t.append(f"|{label}|{d['conditions']}|{d['median']:.4f}x|{d['minimum']:.4f}x|{d['maximum']:.4f}x|")
t+=['','各条件の交互測定比。coldは新規PreparedRegularSupportの初回support構築を含む（オブジェクトの構築・破棄自体は両方式で計時外）。1付近の差は改善とは断定しない。一部grazingは従来探索も残り遅くなる。','', '## VBM 3方式との比較','', '同じ8個の異なる近傍座標を2巡、5方式の順序を回転・反転。各16回の中央値、ms。Uは一様、LDはlinear u=0.5。全方式同じrtol、atol=0。5回warmup後。','', '|case|profile|rtol|Algebraic|Singlepoly|Multipoly|Nopoly|','|---|---|---:|---:|---:|---:|---:|']
for case in ['regular','contact']:
 for tol in [.001,.0001]:
  for u in [0.,.5]:
   vals=[next(r['median_ms'] for r in matched['rows'] if r['case']==case and r['limb']==u and r['rtol']==tol and r['engine']==engine) for engine in ['algebraic','Singlepoly','Multipoly','Nopoly']]
   t.append('|'+ '|'.join([case,'U' if not u else 'LD',str(tol)]+[f'{v:.4f}' for v in vals])+'|')
t+=['','## Support / flux内訳','', '|case|u|rtol|before support ms|after support ms|before flux ms|after flux ms|','|---|---:|---:|---:|---:|---:|---:|']
for r in read('stages.json')['rows']:
 if r['case'] in ['regular','contact']:
  a=r['before_stage_ms'];b=r['after_stage_ms'];t.append(f"|{r['case']}|{r['limb']}|{r['rtol']}|{a[0]+a[1]:.4f}|{b[0]+b[1]:.4f}|{a[2]:.4f}|{b[2]:.4f}|")
t+=['','supportはPreparedと後段探索の合算。段階中央値の和は厳密な時刻配賦ではない。今回はsupport探索を変更していない。一様の計算経路も従来通り。','', '## 検証と限界','', 'Native 18/18、Debug radius/integrator/resultant 3/3 PASS。新しいradius回帰検査は局所角度予算、厳しい元の物理式の積分との一致、追加精度での保持サンプル、valueでパラメータ微分0を確認する。既存resultantの係数包含・演算検査も維持。直接入力324検査、主比較Algebraic 576評価、未使用regular 72条件、接触48条件、LD端点16条件、公開API36条件、2パラメータ規約の有限差分40チェックを実施。予算不足は証明成功にせずfail closed。value APIのparameter_derivative_evaluations=0を保持。','', '採用変更はdouble。既存の局所精度昇格、supportの係数精度、勾配専用経路は維持する。globalな許容誤差は変更せず、値のサンプルを精度追加時に保持する。','', '高精度参照は同じalgebraic実装系列で、独立な物理的真値とは扱わない。VBMとの差だけでも正誤は決めない。従来からの対称LD点でのNopoly非有限16件をrawに保持し、fresh座標での比較と区別する。接触一様でSinglepoly並み、全体30%削減という目標はまだ未達。試作の少数点での一致を本番の高速化と混同しない。','', 'verify-final.shで検証・計測を再実行できる。負の試作も保持。最終コードはfinal-source.tar.gz、変更はsource.patch、入力・バイナリ・結果のhashはprovenance.json / SHA256SUMS。既存dirty作業を保持し、commit/push/worktree作成はしていない。']
t+=['', '## 接触群のプロファイル別比較', '', '|u|rtol|条件数|paired speedup中央値|最小|最大|', '|---|---:|---:|---:|---:|---:|']
for u in [0.,.5]:
 for tol in [.001,.0001]:
  values=[r['median_pair_speedup'] for r in reports['contact']['rows'] if r['limb']==u and r['rtol']==tol]
  t.append(f'|{u}|{tol}|{len(values)}|{statistics.median(values):.4f}x|{min(values):.4f}x|{max(values):.4f}x|')
t+=['', '1付近の差はコード配置や計時変動を含む。一様の数値経路は変更しておらず、一様の短縮を確立したアルゴリズム改善とは扱わない。']
t+=['', '## 評価点と負の試作', '', '代表接触の原座標で、LDサンプル数は1e-3: 1338→1238、1e-4: 2206→1810。半径数は119 / 151で変わらない。この件数は原座標のscreen結果で、fresh近傍の最終時間比較とは区別する。', '', '四次式への変換はselected arcsで高次数物理積分と約1e-16で一致したが、統合試作では係数構築が重く、contact LDはおよそ1.35〜1.70倍の時間になったため除外。独立根と近接根ペアの予測も精度matrixを通ったが、採用構成より明確な時間短縮が得られず除外した。']
(P/'REPORT.md').write_text('\n'.join(t)+'\n')
checks.update(native='18/18 PASS',debug_selected='3/3 PASS',matched_fresh_algebraic_calls=sum(r['count'] for r in matched['rows'] if r['engine']=='algebraic'),known_nopoly_nonfinite=16)
(P/'final-checks.json').write_text(json.dumps(checks,indent=2)+'\n')
with tarfile.open(P.parent/'triple_radial_projection_20261025/final-source.tar.gz') as old: files=[m.name for m in old.getmembers() if m.isfile() and (R/m.name).is_file()]
base='src/lcbinint/magnification/algebraic_boundary/triple/'
new=[]
for n in new:
 if n not in files:files.append(n)
with tarfile.open(P/'final-source.tar.gz','w:gz') as out:
 for n in files:out.add(R/n,arcname=n)
pairs=[('radius_terms.hpp.before',base+'radius_terms.hpp'),('radial_panel.hpp.before',base+'radial_panel.hpp'),('test-radius-before.cpp','tests/triple_algebraic/test_radius.cpp')]
patch=[]
for before,n in pairs:patch.extend(difflib.unified_diff((P/before).read_text().splitlines(True),(R/n).read_text().splitlines(True),fromfile='a/'+n,tofile='b/'+n))
for n in new:patch.extend(difflib.unified_diff([],(R/n).read_text().splitlines(True),fromfile='/dev/null',tofile='b/'+n))
(P/'source.patch').write_text(''.join(patch))
provenance=dict(checkout=str(R),branch=subprocess.check_output(['git','branch','--show-current'],cwd=R,text=True).strip(),head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),baseline='triple_radial_projection_20261025/kernel.so',baseline_sha256=hashlib.sha256((P/'kernel-before.so').read_bytes()).hexdigest(),source_sha256={n:hashlib.sha256((R/n).read_bytes()).hexdigest() for n in files},speedup={label:distribution(q) for label,q in reports.items()})
provenance['reference_sha256']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((P/'references').glob('*.json'))}
(P/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
with (P/'SHA256SUMS').open('w') as out:
 for f in sorted(P.rglob('*')):
  if f.is_file() and not f.is_symlink() and f.name not in ['SHA256SUMS','hash-check.log','finalize.log']:out.write(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f.relative_to(P))+'\n')
print(json.dumps(provenance['speedup'],indent=2))
