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
t=['# Triple: レンズ配置に依存する係数の共有','', '境界多項式をレンズ配置だけの4つの基底と、源ごとのX,Y,rhoの組合せに分解した。既存の厳しい端点予算で使う80-bit係数だけ共有する。double版の共有と、短い通常ケースへの早期filter適用は全体速度が悪化したため除外した。[ALGORITHM.md](ALGORITHM.md)に式・所有権・精度・採否理由を保存。','', 'Baselineは直前のtriple_point_sign/kernel.so。同じ入力、CPU0、数値worker1、atol=0、準備済みgeometry。support構築と積分は計時内、コンパイルは計時外。最終計測中のビルドなし。','', '|条件群|条件数|paired speedup中央値|最小|最大|','|---|---:|---:|---:|---:|']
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
t+=['','supportはPreparedと後段探索の合算。段階中央値の和は厳密な時刻配賦ではない。今回はsupport探索・積分点・根の受理条件を変更せず、必要な係数表の再構築を削った。','', '## 検証と限界','', 'Native 20/20、Debug radius/integrator/lens_coefficients 3/3 PASS。新しいlens_coefficients検査は8960個の係数包含をquad区間の独立構築と比較し、源・rho・配置・質量・半径の変化、identity拒否、lazy初期化、異なる源の同時利用を確認する。既存の46270符号・係数検査も維持。直接入力324検査、主比較Algebraic 576評価、未使用regular 72条件、接触48条件、LD端点16条件、公開API36条件、2パラメータ規約の有限差分40チェックを実施。予算不足は証明成功にせずfail closed。value APIのparameter_derivative_evaluations=0を保持。','', '精度tierは従来通り。doubleの表は直接構築を保つ。既存のhardware 80-bit表は、同じ配置で4回以上成功したqueryの後、実際に64回の非空継続に達した場合だけ配置基底から組み合わせる。単発のcold計算は直接構築を保つ。quad積分・parameter derivative・flux結果cacheは追加しない。','', '高精度参照は同じalgebraic実装系列で、独立な物理的真値とは扱わない。VBMとの差だけでも正誤は決めない。従来からの対称LD点でのNopoly非有限16件をrawに保持し、fresh座標での比較と区別する。接触一様でSinglepoly並み、全体30%削減という目標の達否は上記の測定範囲で判断する。単独のscreen結果を全条件の改善とは扱わない。','', 'verify-final.shで検証・計測を再実行できる。負の試作も保持。最終コードはfinal-source.tar.gz、変更はsource.patch、入力・バイナリ・結果のhashはprovenance.json / SHA256SUMS。既存dirty作業を保持し、commit/push/worktree作成はしていない。']
t+=['', '## 採用しなかった試作', '', 'doubleの配置基底は8960係数テスト等で包含を確認できるが、統合した一様ケースでは遅くなったため使わない。早期filter開始も通常ケースで逆効果となり、64回の開始条件を維持した。microでの係数構築約33〜42倍は全体速度の倍率ではない。負のrawはscreen-integrated.log、paired-late.logと保存した試作source/binaryに残す。']
t+=['', '## 累積比較', '', 'kernel-origin.soは角度最適化前のtriple_radial_projection_20261025/kernel.so。以下も同じ入力の交互測定。今回単体のbefore/afterと混同しない。', '', '|条件群|条件数|累積speedup中央値|最小|最大|', '|---|---:|---:|---:|---:|']
for label,name in [('nearby','cumulative-paired-stream.json'),('contact','cumulative-paired-contact-stream.json')]:
 q=read(name);assert q['status']=='PASS';d=distribution(q)
 t.append(f"|{label}|{d['conditions']}|{d['median']:.4f}x|{d['minimum']:.4f}x|{d['maximum']:.4f}x|")
t+=['', '全条件30%削減は未達。通常ケースと単発coldの改善を示す結果ではない。Warmとcold、各profile/toleranceは分けて評価する。同条件のbefore/after比で改善を判断し、別の条件の絶対時間からLD追加費用などを推測しない。']
t+=['', '## 代表接触の累積改善', '', '|profile|rtol|before ms|after ms|paired speedup|', '|---|---:|---:|---:|---:|']
for r in read('cumulative-paired-contact-stream.json')['rows']:
 if r['case']=='contact':t.append(f"|{'U' if r['limb']==0 else 'LD'}|{r['rtol']}|{r['before_ms']:.4f}|{r['after_ms']:.4f}|{r['median_pair_speedup']:.4f}x|")
activation=read('activation.json');assert activation['status']=='PASS'
t+=['', '## 初期化コスト', '', 'activation.jsonはwarmup無しで新品backendの1〜12回目を追跡する。代表接触LDでは4回目に基底構築の追加約0.33〜0.35 msがあり、5回目以降のthroughputと区別する。4回目で終わる短い列では遅くなり得る。単発cold比較はその初期化を行わない。', '', '|case|u|rtol|query|before ms|after ms|', '|---|---:|---:|---:|---:|---:|']
for r in activation['rows']:
 if r['case']=='contact' and r['index'] in [1,4,5,12]:t.append(f"|{r['case']}|{r['limb']}|{r['rtol']}|{r['index']}|{r['before_ms']:.4f}|{r['after_ms']:.4f}|")
(P/'REPORT.md').write_text('\n'.join(t)+'\n')
checks.update(native='20/20 PASS',debug_selected='3/3 PASS',matched_fresh_algebraic_calls=sum(r['count'] for r in matched['rows'] if r['engine']=='algebraic'),known_nopoly_nonfinite=16)
(P/'final-checks.json').write_text(json.dumps(checks,indent=2)+'\n')
with tarfile.open(P.parent/'triple_point_sign/final-source.tar.gz') as old: files=[m.name for m in old.getmembers() if m.isfile() and (R/m.name).is_file()]
base='src/lcbinint/magnification/algebraic_boundary/triple/'
new=['tests/triple_algebraic/test_lens_coefficients.cpp']
for n in new:
 if n not in files:files.append(n)
for n in ['CMakeLists.txt','tests/triple_algebraic/CMakeLists.txt']:
 if n not in files:files.append(n)
with tarfile.open(P/'final-source.tar.gz','w:gz') as out:
 for n in files:out.add(R/n,arcname=n)
pairs=[(n+'.before',base+n) for n in ['point_polynomial.hpp','angular_topology.hpp','radial_events.hpp','regular_support.hpp','integrator.hpp']]+[('root-cmake-before.txt','CMakeLists.txt'),('tests-cmake-before.txt','tests/triple_algebraic/CMakeLists.txt')]
patch=[]
for before,n in pairs:patch.extend(difflib.unified_diff((P/before).read_text().splitlines(True),(R/n).read_text().splitlines(True),fromfile='a/'+n,tofile='b/'+n))
for n in new:patch.extend(difflib.unified_diff([],(R/n).read_text().splitlines(True),fromfile='/dev/null',tofile='b/'+n))
(P/'source.patch').write_text(''.join(patch))
provenance=dict(checkout=str(R),branch=subprocess.check_output(['git','branch','--show-current'],cwd=R,text=True).strip(),head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),baseline='triple_point_sign/kernel.so',baseline_sha256=hashlib.sha256((P/'kernel-before.so').read_bytes()).hexdigest(),source_sha256={n:hashlib.sha256((R/n).read_bytes()).hexdigest() for n in files},speedup={label:distribution(q) for label,q in reports.items()})
provenance['cumulative_speedup']={label:distribution(read(name)) for label,name in [('nearby','cumulative-paired-stream.json'),('contact','cumulative-paired-contact-stream.json')]}
provenance['origin_sha256']=hashlib.sha256((P/'kernel-origin.so').read_bytes()).hexdigest()
provenance['reference_sha256']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((P/'references').glob('*.json'))}
import platform
provenance['hardware']={'host':platform.node(),'machine':platform.machine(),'cpu_model':next((line.split(':',1)[1].strip() for line in pathlib.Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),None)}
(P/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
with (P/'SHA256SUMS').open('w') as out:
 for f in sorted(P.rglob('*')):
  if f.is_file() and not f.is_symlink() and f.name not in ['SHA256SUMS','hash-check.log','finalize.log']:out.write(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f.relative_to(P))+'\n')
print(json.dumps(provenance['speedup'],indent=2))
