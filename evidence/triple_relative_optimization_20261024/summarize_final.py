import pathlib,json,statistics,csv,hashlib,subprocess,tarfile,re,datetime,platform,sys
P=pathlib.Path(__file__).resolve().parent;root=P.parents[1]
manifest=json.loads((P/'final67-matrix/manifest.json').read_text());rows=[]
for case in manifest['inputs']:
 for tol in (.001,.0001):
  for limb in (0.,.5):
   record={e:json.loads((P/'final67-matrix'/f'{case}-r{tol}-u{limb}-{e}.json').read_text()) for e in ('algebraic','vbm')}
   assert all(d['status']=='ok' and len(d['samples'])==3 for d in record.values())
   a=record['algebraic']['samples'];b=record['vbm']['samples'];ref=json.loads((P/'strict-reference64'/f'{case}-u{limb}.jsonl').read_text());assert ref['converged'] and all(x['converged'] for x in a)
   am=statistics.median(x['seconds'] for x in a[1:]);bm=statistics.median(x['seconds'] for x in b[1:])
   row=dict(case=case,rtol=tol,limb=limb,algebraic_ms=am*1e3,vbm_ms=bm*1e3,vbm_over_algebraic=bm/am,cold_algebraic_ms=a[0]['seconds']*1e3,cold_vbm_ms=b[0]['seconds']*1e3,mu=a[-1]['mu'],reference_mu=ref['mu'],relative_difference=abs(a[-1]['mu']-ref['mu'])/ref['mu'],vbm_relative_difference=abs(b[-1]['mu']-ref['mu'])/ref['mu'],error_estimate=a[-1]['error_estimate'],support_route=a[-1]['support_route'],bounded_components=a[-1]['bounded_components'],bounded_component_error=a[-1]['bounded_component_error'],nodes=a[-1]['nodes'],quad_samples=a[-1]['quad'],event_boxes=a[-1]['boxes'])
   assert row['relative_difference']<=tol;rows.append(row)
with (P/'summary.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
batch=[];batch_manifest=json.loads((P/'batch67/manifest.json').read_text())
for c in batch_manifest['conditions']:
 d=json.loads((P/'batch67'/f"{c['key']}.json").read_text());a=d['algebraic']['samples'][1:];b=d['vbm']['samples'][1:];assert len(a)==len(b)==48 and all(x['converged'] for x in a)
 batch.append(dict(key=c['key'],algebraic_ms=1e3*statistics.median(x['seconds'] for x in a),vbm_ms=1e3*statistics.median(x['seconds'] for x in b),maximum_pairwise_relative_difference=max(abs(x['mu']-y['mu'])/x['mu'] for x,y in zip(a,b))))
with (P/'batch-summary.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=batch[0]);w.writeheader();w.writerows(batch)
public=json.loads((P/'public-values-final67.json').read_text());assert public['status']=='PASS'
gradients={k:json.loads((P/f'public-gradient-{k}67.json').read_text()) for k in ('vbm','lcbinint')};assert all(d['status']=='PASS' for d in gradients.values())
extra=json.loads((P/'ld-extremes67.json').read_text());fresh=json.loads((P/'batch-reference67.json').read_text())
summary=dict(single_point_rows=rows,batch_rows=batch,public_value_conditions=len(public['rows']),public_maximum_relative_difference=max(x['relative_difference'] for x in public['rows']),extra_limb_conditions=len(extra),extra_limb_maximum_relative_difference=max(x['relative_difference'] for x in extra),fresh_source_comparisons=len(fresh['rows']),fresh_source_maximum_relative_difference=max(x['relative_difference'] for x in fresh['rows']),fresh_source_reference_count=len(fresh['references']))
(P/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
# Freeze the actual quoted-include source dependency closure, including new files.
selected={pathlib.Path(x) for x in ('CMakeLists.txt','python/bind_triple_algebraic.cpp','python/bind_triple_algebraic.hpp','python/bindings.cpp','python/lcbinint/__init__.py','docs/design/triple-algebraic-integration-plan.md','src/lcbinint/magnification/finite_source_magnifier.cpp','src/lcbinint/magnification/point_source_magnifier.cpp','src/lcbinint/math/polynomial_roots.cpp','src/lcbinint/model/triple_lens_geometry.cpp') if (root/x).exists()}
selected.update(x.relative_to(root) for folder in ('src/lcbinint/magnification/algebraic_boundary/triple','tests/triple_algebraic') for x in (root/folder).rglob('*') if x.is_file())
selected.update(x.relative_to(root) for x in (P/'point_final.cpp',P/'point_batch.cpp',P/'run.py',P/'run_batch67.py',P/'point_reference64.cpp',P/'audit_public67.py',P/'audit_batch67.py',P/'audit_ld_extremes67.py',P/'check_budget67.py',P/'summarize_final.py'))
queue=list(selected)
while queue:
 relative=queue.pop();file=root/relative
 if file.suffix not in ('.hpp','.h','.cpp','.c'):continue
 for name in re.findall(r'^\s*#include\s*"([^"]+)"',file.read_text(),re.M):
  choices=[file.parent/name,root/'src'/name,root/'include'/name,root/'third_party/skowron_gould'/name]
  for candidate in choices:
   if candidate.is_file():
    rel=candidate.resolve().relative_to(root)
    if rel not in selected:selected.add(rel);queue.append(rel)
    break
hashes={str(x):hashlib.sha256((root/x).read_bytes()).hexdigest() for x in sorted(selected)}
with tarfile.open(P/'final-source67.tar.gz','w:gz') as t:
 for x in sorted(selected):t.add(root/x,arcname=str(x))
commands={
 'build':'cmake --build build-triple-native -j2',
 'native_tests':'ctest --test-dir build-triple-native --output-on-failure',
 'matrix':'/home/nunota/.miniconda3/envs/myenv/bin/python evidence/triple_relative_optimization_20261024/run.py NEW_LABEL point_final67',
 'batch':'/home/nunota/.miniconda3/envs/myenv/bin/python evidence/triple_relative_optimization_20261024/run_batch67.py',
 'point_compile':'/usr/bin/c++ -O3 -DNDEBUG -std=c++17 -fno-fast-math -ffp-contract=off -Isrc evidence/triple_relative_optimization_20261024/point_final.cpp build-triple-native/CMakeFiles/lcbinint_lightcurve.dir/src/lcbinint/model/triple_lens_geometry.cpp.o build-triple-native/liblcbinint_magnification.a -o evidence/triple_relative_optimization_20261024/point_final67 -lquadmath'}
files=[P/'point_final67',P/'point_batch67',P/'point_reference64',root/'build-triple-native/liblcbinint_magnification.a',pathlib.Path(public['extension']),P/'final-source67.tar.gz']
provenance=dict(timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),root=str(root),branch=subprocess.check_output(['git','branch','--show-current'],cwd=root,text=True).strip(),head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),tracked_dirty_paths=subprocess.check_output(['git','diff','--name-only'],cwd=root,text=True).splitlines(),platform=platform.platform(),hostname=platform.node(),python=sys.executable,compiler=subprocess.check_output(['/usr/bin/c++','--version'],text=True).splitlines()[0],cpu_affinity=manifest['cpu'],lscpu=subprocess.check_output(['lscpu'],text=True),commands=commands,source_sha256=hashes,artifact_sha256={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
provenance['native_configuration']={}
for line in (root/'build-triple-native/CMakeCache.txt').read_text().splitlines():
 if re.match(r'(CMAKE_BUILD_TYPE|CMAKE_CXX_COMPILER|CMAKE_CXX_FLAGS|LCBININT_ENABLE_OPENMP|LCBININT_ENABLE_JAX_FFI):',line):
  key,value=line.split('=',1);provenance['native_configuration'][key]=value
provenance['native_compile_flags']={target:(root/f'build-triple-native/CMakeFiles/{target}.dir/flags.make').read_text() for target in ('lcbinint_magnification','lcbinint_python')}
provenance['vbm_version']=manifest['vbm']
provenance['strict_reference_configuration']=dict(atol=0,rtol=1e-8,maximum_refinements=1024,route='full_support')
(P/'provenance-final67.json').write_text(json.dumps(provenance,indent=2)+'\n')
lookup={(r['case'],r['rtol'],r['limb']):r for r in rows}
lines=['# Triple algebraic: relative-tolerance optimization report','',
'## 結果','',
'**目標は部分達成。全ケースでの達成ではない。** 一様光源は、配置キャッシュがある惑星質量比・遠方点でVBMと同程度〜速い領域に入った。通常点の一部とコースティックを横切る点はまだ遅い。周辺減光は接触・大光源・共線配置などで有利になったが、通常点では負けるケースも残る。','',
'LightCurve APIを使わず、3レンズ位置・正規化質量・光源位置・rhoを与える一点積分を評価した。atol=0、rtol=1e-3 / 1e-4、線形周辺減光係数u=0 / 0.5。VBMはSinglepoly、Tol=0、RelTol=rtol、uniform=MultiMag、dark=MultiMagDark(...,0)。MultiMag2や外側のpoint/hex選択は使っていない。','',
'同じCPUへ固定、1スレッド、同じ入力。共有ホストなのでスケジューリングや周波数の揺らぎは残る。各一点を別プロセスで3回評価し、最初の呼出しをcold、後ろ2回の中央値を定常値として分けた。定常値にも毎回のサポート決定と積分を含む。キャッシュはレンズ配置のコースティック包囲と安全な像数で、光度や一点の積分結果はキャッシュしない。VBMのSetLensGeometryとこちらの座標系変換は計時外。こちらの初回コースティック構築はcold値に含む。','',
'## 一点の定常時間','',
'セルは **algebraic / VBM [ms]**。速度だけでなく全36条件で収束を確認。全値はsummary.csv、初回時間も同CSVに保存。','']
for tol in (.001,.0001):
 lines += [f'### rtol={tol:g}','','| case | 一様光源 [ms] | 周辺減光 u=0.5 [ms] |','|---|---:|---:|']
 for case in manifest['inputs']:
  values=[lookup[(case,tol,u)] for u in (0.,.5)]
  lines.append(f"| {case} | {values[0]['algebraic_ms']:.3f} / {values[0]['vbm_ms']:.3f} | {values[1]['algebraic_ms']:.3f} / {values[1]['vbm_ms']:.3f} |")
 lines.append('')
lines += ['## 初回の時間','','rtol=1e-4、u=0。こちらの初回には配置キャッシュ構築を含む。初回は各1測定であり、定常値と区別する。','','| case | cold algebraic [ms] | cold VBM [ms] |','|---|---:|---:|']
for case in ('regular','planet','far','symmetric'):
 r=lookup[(case,.0001,0.)];lines.append(f"| {case} | {r['cold_algebraic_ms']:.3f} | {r['cold_vbm_ms']:.3f} |")
lines.append('')
lines += ['## 毎回光源位置を変えた比較','','4配置×48座標=192個の異なる位置を、2許容誤差×2周辺減光で評価した計768条件。両実装とも配置ごとに基準点を1回warmupした後、48個の新しい座標を直接積分した。algebraicは768/768で収束。各条件の中央値であり、同一点だけの再利用による数字ではない。cold構築時間は別の一点表に保存。','','| case / rtol | 一様光源 alg / VBM [ms] | 周辺減光 alg / VBM [ms] |','|---|---:|---:|']
blookup={r['key']:r for r in batch}
for case in ('regular','planet','far','symmetric'):
 for tol in (.001,.0001):
  a=blookup[f'{case}-r{tol}-u0.0'];b=blookup[f'{case}-r{tol}-u0.5'];lines.append(f"| {case} / {tol:g} | {a['algebraic_ms']:.3f} / {a['vbm_ms']:.3f} | {b['algebraic_ms']:.3f} / {b['vbm_ms']:.3f} |")
lines += ['', '## 精度と微分の確認','',
'- Debugの独立ヘッダテスト14/14、nativeのテスト17/17を通過。共通binary数値表の遅延初期化は、全8レベルで節点・重み・補間行列のbitwise一致を確認。',
'- 新経路の監査: 120点中117点でサポート計画が完成。118個の像数判定をnative point solverと照合（最大10像）、450個のquad像位置・停留条件の範囲チェック、48条件の厳格値比較を通過。拒否した点は全域経路へ戻る。',
 f"- 公開APIの36条件は、全域サポート経路のrtol=1e-8参照と照合し、最大相対差 {summary['public_maximum_relative_difference']:.3g}。要求相対誤差と報告誤差の両方の範囲内。値のみの呼出しではパラメータ微分評価が0。",
 f"- u=0.2,1.0の追加{len(extra)}条件も同じ判定を通過。新しい座標での48条件（24個の厳格参照値）も通過し、最大相対差 {summary['fresh_source_maximum_relative_difference']:.3g}。",
'- contact / regular / large / asymmetricの4ケースを別のGauss-Kronrod61積分で確認。サポート計画と角度根は共有するため、完全に独立な被覆の証明とは呼ばない。新経路と全域経路のサポート照合は別途行った。',
'- 公開APIのvbm / lcbinint両パラメータ規約について10個の解析微分を2刻みの中心差分と照合し、両方PASS。微分経路は境界の厳格再精密化を保ち、寄与を範囲で代用したサポート計画を受け付けない。',
'- event_box_budget=1の公開APIチェックで、新経路が予算を迂回せず未収束として返すことを確認。非有限のcritical係数も新経路を拒否する。','',
'厳格参照はatol=0、rtol=1e-8、最大refinement=1024。通常の160回ではcontactのuniformやlargeのdarkが予算切れとなる例を保存している。要求された1e-3/1e-4の計測は160回のまま全て収束。参照の許容誤差を緩めたのではなく、参照だけ計算予算を増やした。', '',
'VBMとのずれだけで正誤は決めない。VBM値と参照との差もsummary.csvに保存した。厳格参照も有限精度と共有プリミティブの限界があり、ここでの成功は測定した範囲での検証である。','',
'## 実装した削減','',
'1. binaryのcaustic-tree方式を6個のcritical根へ拡張し、連続位相の包囲、像数、直前の安全なsource領域の再利用を実装。配置が変われば破棄し、近傍の新しいsourceはclearanceから像数を再利用する。',
'2. causticを横切らないsourceでは、source境界を像ごとに追跡して全停留点を囲う。主レンズの大きな項が厳密に消える停留条件を使い、条件の悪い逆ヤコビアンの相殺を避ける。',
'3. 暗い像全体の寄与が範囲で決まる場合だけ積分を省き、その中心値と誤差幅を最終値へ足す。固定の質量比閾値や無条件のpoint近似ではない。',
'4. 未確定の角度根だけをquadへ上げ、既に求めた根と根数を保持。境界区間が重なる値積分では共通cutを使い、残る環状領域の全誤差を計上。微分は別の厳格経路。',
'5. 値の角度積分は1/3点の埋込み対から始め、半径方向と角度方向の誤差を分けて必要な方だけ増やす。親と既存節点を保持。厳格要求と微分は従来の制御を維持。',
'6. 共通Fejer / weighted / linear表を必要なレベルだけ構築。doubleで済む局所計算をquadへ一括昇格せず、不要な多項式再構築も除いた。','',
'物理写像だけの広域分割、単純なseed追加、緩いforward-dot置換など、遅くなった試作は採用しなかった。途中のファイルは実験記録で、最終ソースはfinal-source67.tar.gzとprovenance-final67.jsonで固定。D14の多項式・solverは実行しない。','',
'## 残る課題','',
'- コースティックを横切るsourceは全域Bernsteinサポートへ戻る。この準備が依然数msあり、一様光源はVBMに数倍〜十数倍遅い。binaryのcritical近傍の局所的な被覆・frontier相当をここへ入れるのが次の主課題。',
'- regularの周辺減光は、角度・半径積分と境界決定がまだVBMより重い。全ての周辺減光で大幅勝利、という目標は未達。',
'- 配置キャッシュのcold構築は別コスト。配置が毎点変わる使い方を、固定配置の定常値で速いとは主張しない。LightCurveの速度をこの一点結果から推定しない。','',
'## 再現と成果物','',
'- `summary.csv`, `summary.json`: 全9ケース×2誤差×2周辺減光の時間・精度・失敗状態。',
'- `final67-matrix/`: 生の72ジョブ、216回の計測と入力・実行ファイルhash。',
'- `batch67/`, `batch-summary.csv`, `batch-reference67.json`: 新しい座標での生データと厳格照合。',
'- `public-values-final67.json`, `ld-extremes67.json`, `public-gradient-*67.json`, `public-budget67.json`: 公開API監査。',
'- `strict-reference64/`, `independent-GK-final64-*.log`: 参照値。参照用binaryもhashを保存。',
'- `native-tests67.log`, `native-detail67.log`, `debug-tests65.log`: 最終nativeと共通ルールの検証。',
'- `final-source67.tar.gz`, `provenance-final67.json`: source依存閉包、HEAD、実行環境、binary/extension hash、再現コマンド。',
'- 設計の根拠: `docs/design/triple-algebraic-integration-plan.md`。','']
(P/'REPORT.md').write_text('\n'.join(lines))
print('saved REPORT.md, summary.csv/json, batch-summary.csv, final-source67.tar.gz, provenance-final67.json')
print('public max relative difference',summary['public_maximum_relative_difference'])
print('fresh-source max relative difference',summary['fresh_source_maximum_relative_difference'])
