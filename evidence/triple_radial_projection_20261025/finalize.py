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
t=['# Triple: 半径28次resultantによる接触探索','', '二変数の全イベント探索を、半径二乗の28次support多項式で先に解く方式へ変更した。証明できなかった帯だけ既存探索へ渡す。数式・完全性・精度設計は[ALGORITHM.md](ALGORITHM.md)。D14経路は使わない。','', 'Baselineは直前のtriple_event_search_20261025/kernel.so。同じ入力、CPU0、数値worker1、atol=0、準備済みgeometry。support構築と積分は計時内、コンパイルは計時外。最終計測中のビルドなし。','', '|条件群|条件数|paired speedup中央値|最小|最大|','|---|---:|---:|---:|---:|']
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
t+=['','supportはPreparedと後段探索の合算。段階中央値の和は厳密な時刻配賦ではない。代表接触では12イベントを一次元側で証明でき、二変数探索箱は0。','', '## 検証と限界','', 'Native 18/18、Debug events/integrator/resultant 3/3 PASS。厳密Gaussian rationalから生成したBernstein係数87個の包含、誤差半径演算16000端点チェックもPASS。直接入力324検査、主比較Algebraic 576評価、未使用regular 72条件、接触48条件、LD端点16条件、公開API36条件、2パラメータ規約の有限差分40チェックを実施。予算不足は証明成功にせずfail closed。value APIのparameter_derivative_evaluations=0を保持。','', '係数構築だけhardware 80-bit（64-bit仮数）、根分離・積分はdouble。binary64係数構築では近接根の分離に失敗した比較をprecision.logに保存。新たな全面quadは追加していない。','', '高精度参照は同じalgebraic実装系列で、独立な物理的真値とは扱わない。VBMとの差だけでも正誤は決めない。従来からの対称LD点でのNopoly非有限16件をrawに保持し、fresh座標での比較と区別する。接触一様でSinglepoly並みという目標はまだ未達。','', 'verify-final.shで検証・計測を再実行できる。負の試作も保持。最終コードはfinal-source.tar.gz、変更はsource.patch、入力・バイナリ・結果のhashはprovenance.json / SHA256SUMS。既存dirty作業を保持し、commit/push/worktree作成はしていない。']
(P/'REPORT.md').write_text('\n'.join(t)+'\n')
checks.update(native='18/18 PASS',debug_selected='3/3 PASS',matched_fresh_algebraic_calls=sum(r['count'] for r in matched['rows'] if r['engine']=='algebraic'),known_nopoly_nonfinite=16)
(P/'final-checks.json').write_text(json.dumps(checks,indent=2)+'\n')
with tarfile.open(P.parent/'triple_event_search_20261025/final-source.tar.gz') as old: files=[m.name for m in old.getmembers() if m.isfile() and (R/m.name).is_file()]
base='src/lcbinint/magnification/algebraic_boundary/triple/'
new=[base+x for x in ['coefficient_ball.hpp','support_resultant.hpp','projected_radial_events.hpp']]+['tests/triple_algebraic/test_resultant.cpp','tests/triple_algebraic/resultant_reference.hpp']
for n in new:
 if n not in files:files.append(n)
with tarfile.open(P/'final-source.tar.gz','w:gz') as out:
 for n in files:out.add(R/n,arcname=n)
pairs=[('radial_events.hpp.before',base+'radial_events.hpp'),('regular_support.hpp.before',base+'regular_support.hpp'),('bind-triple-before.cpp','python/bind_triple_algebraic.cpp'),('test-regular-before.cpp','tests/triple_algebraic/test_regular.cpp'),('tests-cmake-before.txt','tests/triple_algebraic/CMakeLists.txt')]
patch=[]
for before,n in pairs:patch.extend(difflib.unified_diff((P/before).read_text().splitlines(True),(R/n).read_text().splitlines(True),fromfile='a/'+n,tofile='b/'+n))
for n in new:patch.extend(difflib.unified_diff([],(R/n).read_text().splitlines(True),fromfile='/dev/null',tofile='b/'+n))
(P/'source.patch').write_text(''.join(patch))
provenance=dict(checkout=str(R),branch=subprocess.check_output(['git','branch','--show-current'],cwd=R,text=True).strip(),head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),baseline='triple_event_search_20261025/kernel.so',baseline_sha256=hashlib.sha256((P/'kernel-before.so').read_bytes()).hexdigest(),source_sha256={n:hashlib.sha256((R/n).read_bytes()).hexdigest() for n in files},speedup={label:distribution(q) for label,q in reports.items()})
(P/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
with (P/'SHA256SUMS').open('w') as out:
 for f in sorted(P.rglob('*')):
  if f.is_file() and not f.is_symlink() and f.name not in ['SHA256SUMS','hash-check.log','finalize.log']:out.write(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f.relative_to(P))+'\n')
print(json.dumps(provenance['speedup'],indent=2))
