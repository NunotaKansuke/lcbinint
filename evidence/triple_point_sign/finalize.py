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
t=['# Triple: 共有境界多項式による端点の符号証明','', '各根の両端で繰り返していた物理式の区間評価を、共有した境界多項式の符号filterで先に処理する。符号が確定しない端点だけ従来の物理式による証明へ戻す。完全性・精度・pole除外・cache identityの条件は[ALGORITHM.md](ALGORITHM.md)。','', 'Baselineは直前のtriple_angular_adaptation/kernel.so。同じ入力、CPU0、数値worker1、atol=0、準備済みgeometry。support構築と積分は計時内、コンパイルは計時外。最終計測中のビルドなし。','', '|条件群|条件数|paired speedup中央値|最小|最大|','|---|---:|---:|---:|---:|']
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
t+=['','supportはPreparedと後段探索の合算。段階中央値の和は厳密な時刻配賦ではない。今回はsupportイベント探索や積分点を変更せず、積分内での境界根の証明を軽くした。','', '## 検証と限界','', 'Native 19/19、Debug radius/integrator/point_sign 3/3 PASS。新しいpoint_sign検査はdouble/80-bitの係数包含と符号を、quad区間の独立な物理式と比較する。近接根・両chart・非有限係数のfail closedも確認。直接入力324検査、主比較Algebraic 576評価、未使用regular 72条件、接触48条件、LD端点16条件、公開API36条件、2パラメータ規約の有限差分40チェックを実施。予算不足は証明成功にせずfail closed。value APIのparameter_derivative_evaluations=0を保持。','', '通常の端点予算ではdouble、1e-10未満の厳しい端点予算ではhardware 80-bitの係数filterを使う。判定不能な符号は従来の物理区間へfallback。quad積分やparameter derivativeは追加していない。初回64回の非空継続ではfilter表を作らず、短い通常ケースの固定費を抑える。','', '高精度参照は同じalgebraic実装系列で、独立な物理的真値とは扱わない。VBMとの差だけでも正誤は決めない。従来からの対称LD点でのNopoly非有限16件をrawに保持し、fresh座標での比較と区別する。接触一様でSinglepoly並み、全体30%削減という目標の達否は上記の測定範囲で判断する。単独のscreen結果を全条件の改善とは扱わない。','', 'verify-final.shで検証・計測を再実行できる。負の試作も保持。最終コードはfinal-source.tar.gz、変更はsource.patch、入力・バイナリ・結果のhashはprovenance.json / SHA256SUMS。既存dirty作業を保持し、commit/push/worktree作成はしていない。']
t+=['', '## 採用しなかった試作', '', '物理式自体を誤差半径付き演算で評価する直接置換は38000検査を通ったが、既存の区間式より約1.5倍遅くなり除外した。多項式filterのdoubleだけの版は一様では有効だが、厳しい端点予算では判定不能が増えてLDで追加費用が残った。doubleとhardware-80のmicro-ablationはpolynomial.log、統合試作はscreen-integrated.log / screen-wide.logに保存する。']
t+=['', '## 累積比較', '', 'kernel-origin.soは角度最適化前のtriple_radial_projection_20261025/kernel.so。以下も同じ入力の交互測定。今回単体のbefore/afterと混同しない。', '', '|条件群|条件数|累積speedup中央値|最小|最大|', '|---|---:|---:|---:|---:|']
for label,name in [('nearby','cumulative-paired-stream.json'),('contact','cumulative-paired-contact-stream.json')]:
 q=read(name);assert q['status']=='PASS';d=distribution(q)
 t.append(f"|{label}|{d['conditions']}|{d['median']:.4f}x|{d['minimum']:.4f}x|{d['maximum']:.4f}x|")
t+=['', '32継続で表を作る最初の版は36半径の対称LD例で約45%遅くなり、採用しなかった。trial-threshold32/に全rawを保持。64継続まで表を作らず、未使用表のstorageをshared immutable pointerへ変えた版を最終検証した。', '', '全条件で30%削減したという結論ではない。通常ケースはほぼ変化しない。接触一様やLDの改善も条件別の分布で評価する。']
(P/'REPORT.md').write_text('\n'.join(t)+'\n')
checks.update(native='19/19 PASS',debug_selected='3/3 PASS',matched_fresh_algebraic_calls=sum(r['count'] for r in matched['rows'] if r['engine']=='algebraic'),known_nopoly_nonfinite=16)
(P/'final-checks.json').write_text(json.dumps(checks,indent=2)+'\n')
with tarfile.open(P.parent/'triple_angular_adaptation/final-source.tar.gz') as old: files=[m.name for m in old.getmembers() if m.isfile() and (R/m.name).is_file()]
base='src/lcbinint/magnification/algebraic_boundary/triple/'
new=[base+'point_polynomial.hpp','tests/triple_algebraic/test_point_sign.cpp']
for n in new:
 if n not in files:files.append(n)
with tarfile.open(P/'final-source.tar.gz','w:gz') as out:
 for n in files:out.add(R/n,arcname=n)
pairs=[('angular_topology.hpp.before',base+'angular_topology.hpp'),('radius_terms.hpp.before',base+'radius_terms.hpp'),('tests-cmake-before.txt','tests/triple_algebraic/CMakeLists.txt')]
patch=[]
for before,n in pairs:patch.extend(difflib.unified_diff((P/before).read_text().splitlines(True),(R/n).read_text().splitlines(True),fromfile='a/'+n,tofile='b/'+n))
for n in new:patch.extend(difflib.unified_diff([],(R/n).read_text().splitlines(True),fromfile='/dev/null',tofile='b/'+n))
(P/'source.patch').write_text(''.join(patch))
provenance=dict(checkout=str(R),branch=subprocess.check_output(['git','branch','--show-current'],cwd=R,text=True).strip(),head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),baseline='triple_angular_adaptation/kernel.so',baseline_sha256=hashlib.sha256((P/'kernel-before.so').read_bytes()).hexdigest(),source_sha256={n:hashlib.sha256((R/n).read_bytes()).hexdigest() for n in files},speedup={label:distribution(q) for label,q in reports.items()})
provenance['cumulative_speedup']={label:distribution(read(name)) for label,name in [('nearby','cumulative-paired-stream.json'),('contact','cumulative-paired-contact-stream.json')]}
provenance['origin_sha256']=hashlib.sha256((P/'kernel-origin.so').read_bytes()).hexdigest()
provenance['reference_sha256']={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((P/'references').glob('*.json'))}
(P/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
with (P/'SHA256SUMS').open('w') as out:
 for f in sorted(P.rglob('*')):
  if f.is_file() and not f.is_symlink() and f.name not in ['SHA256SUMS','hash-check.log','finalize.log']:out.write(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f.relative_to(P))+'\n')
print(json.dumps(provenance['speedup'],indent=2))
