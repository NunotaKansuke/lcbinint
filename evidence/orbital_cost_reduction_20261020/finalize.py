from pathlib import Path
import hashlib,json,subprocess,platform,shutil
import numpy as np
r=Path.cwd();e=r/'evidence/orbital_cost_reduction_20261020'
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
assert json.loads((e/'finished2.json').read_text())['all_passed']
manifest=json.loads((e/'validation2-source.json').read_text())
assert all(sha(r/f)==h for f,h in manifest.items())
main=json.loads((e/'comparison2.json').read_text());external=json.loads((e/'external-counters.json').read_text());first=json.loads((e/'comparison.json').read_text())
raw={m:np.load(e/(m+'-phase2-values.npz')) for m in ['before','newton','candidate']};parity=[]
for key in raw['candidate'].files:
 a=raw['candidate'][key];assert np.isfinite(a).all()
 row={'key':key,'n':len(a)}
 for mode in ['before','newton']:
  b=raw[mode][key];row[mode+'_max_scaled_difference']=float(np.max(abs(a-b)/np.maximum(1,abs(b))))
 parity.append(row)
(e/'raw-parity2.json').write_text(json.dumps(parity,indent=2)+'\n')
rng=np.random.default_rng(20261020)
for row in main['rows']:
 ratios=np.array([s['before__kepler']['cycles']/s['candidate__kepler']['cycles'] for s in row['samples']]);boot=np.median(rng.choice(ratios,size=(20000,len(ratios))),axis=1)
 row['cycle_gain_bootstrap_95_percentile']=np.quantile(boot,[.025,.975]).tolist()
 row['instruction_gain_before_to_candidate']={o:float(np.median([a['before__'+o]['instructions']/a['candidate__'+o]['instructions'] for a in row['samples']])) for o in ['static','kepler']}
coverage=all(v['counter_coverage_valid'] for row in main['rows'] for sample in row['samples'] for v in sample.values())
assert coverage
freq=[v['cycles']/v['cpu_seconds']/1e9 for row in main['rows'] for sample in row['samples'] for v in sample.values()]
summary={'branch':subprocess.check_output(['git','branch','--show-current'],text=True).strip(),'head':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'committed':False,'comparison':[{k:v for k,v in row.items() if k!='samples'} for row in main['rows']],'external':[{k:v for k,v in row.items() if k!='samples'} for row in external['rows']],'all_test_source_hashes_match':True,'counter_coverage_valid':coverage,'effective_user_cycles_per_cpu_second_GHz_range':[min(freq),max(freq)],'python_tests':{'passed':548,'skipped':3},'orbital_tests_passed':30,'cpp_dynamic_point_cold_comparisons':1600,'cpp_caustic_containing_disks':30600,'independent_accuracy':json.loads((e/'accuracy2-gate.json').read_text())['passed'],'gradient_gate':json.loads((e/'gradient2-gate.json').read_text())['passed'],'unrelated_dirty_file':'evidence/backend_cleanup_20261018/run_tests.py'}
(e/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
for f in manifest:
 if f.startswith('build-'):continue
 dest=e/'final-source'/f;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(r/f,dest)
for name in ['lcbinint','lcbinint_jax']:shutil.copytree(r/'build-point-selector'/name,e/'final-native'/name,dirs_exist_ok=True)
paths=[f for f in manifest if not f.startswith('build-')];new='src/lcbinint/magnification/binary_caustic_tree.hpp';tracked=[f for f in paths if f!=new]
patch=subprocess.check_output(['git','diff','--',*tracked]);extra=subprocess.run(['git','diff','--no-index','--','/dev/null',new],capture_output=True);assert extra.returncode==1;(e/'source.patch').write_bytes(patch+extra.stdout)
external_roots={'autodiff_vbm':Path('/rogue1_8/nunota/moasarc-ecosystem/integration/autodiff-vbm'),'microjax':Path('/rogue1_8/nunota/microjax'),'microlux':Path('/rogue1_8/nunota/microlux')}
external_prov={}
for name,path in external_roots.items():
 external_prov[name]={'path':str(path),'head':subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip(),'tracked_status':subprocess.check_output(['git','-C',str(path),'status','--short','-uno'],text=True)}
files=[r/'evidence/kb230598_api_comparison_20261018/inputs.json',r/'evidence/kb230598_api_comparison_20261018/epochs.npz',r/'evidence/kb230598_hmc_gradient_20261019/photometry.npz',r/'evidence/algebraic_lom_profile_20261019/geometry.txt']
source_refs=[external_roots['autodiff_vbm']/'native/vbm_ffi.cpp',external_roots['autodiff_vbm']/'native/vbm_limb_ffi.cpp',external_roots['microjax']/'src/microjax/multipole.py',external_roots['microjax']/'src/microjax/inverse_ray/cpu/one_shot.py',external_roots['microlux']/'src/microlux/basic_function.py',r/'evidence/library_comparison_20261016/vbm561/VBMicrolensing/lib/VBMicrolensingLibrary.cpp']
provenance={'host':platform.node(),'checkout':str(r),'branch':summary['branch'],'head':summary['head'],'source_and_native_hashes':manifest,'inputs':{str(f):sha(f) for f in files},'implementation_sources_inspected':{str(f):sha(f) for f in source_refs},'external_checkouts':external_prov,'phase1_ready':first['ready'],'phase2_ready':main['ready'],'external_counter_ready':external['ready'],'counter_definition':'perf_event_open user-only cycles/instructions; group per pre-existing thread; all thread sums; no sampling; coverage checked on every call','timing_definition':'CPU0, BLAS/OMP/MKL1, float64, 77843 epochs, atol=rtol=1e-3, ordinary LightCurve API / full public VBM APIs; compile/warmup/model construction/I/O excluded; JAX synchronized','phase1_note':'Comparison completed and retained. Its waiting coordinator was stopped before full tests; final full tests ran once after the point predictor build. Phase1-source matches validation-source.json.','external_note':'Timing pins loaded native hashes, not a claim that external dirty source is identical to its existing binary or latest upstream. No external build or source was modified.'}
(e/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
if (e/'routing-counts.json').exists():
 routing=json.loads((e/'routing-counts.json').read_text())
else:
 # Route counts are diagnostics, not a timing sample.
 exec(compile((r/'evidence/algebraic_lom_20261019/benchmark.py').read_text().split('rows=[];profiles=[]')[0],'route_setup','exec'))
 routing=[]
 for orbit in ['static','kepler']:
  for profile in ['uniform','paper_ld']:
   groups={}
   for dataset in info['datasets']:
    limb=0.0 if profile=='uniform' else coeff[dataset['band']]
    groups.setdefault(limb,[]).append(epochs[dataset['name']])
   counts={};total=converged=seeds=certified=0
   for limb,items in sorted(groups.items()):
    value=model(limb,orbit=orbit)(np.concatenate(items),p,with_diagnostics=True)
    methods,ns=np.unique(value.diagnostics['finite_source_method'],return_counts=True)
    for method,n in zip(methods,ns):counts[str(method)]=counts.get(str(method),0)+int(n)
    total+=len(value.magnifications);converged+=int(np.sum(value.value_converged));seeds+=int(np.sum(value.seed_support_proven));certified+=int(np.sum(value.support_certified))
   routing.append({'orbit':orbit,'profile':profile,'n':total,'methods':counts,'value_converged':converged,'seed_support_proven':seeds,'support_certified':certified})
 (e/'routing-counts.json').write_text(json.dumps(routing,indent=2)+'\n')
lines=['# LOM計算の追加削減とVBM実装の比較','',f"ブランチ `{summary['branch']}`。HEAD `{summary['head']}`。変更は未コミット。",'', '## 結論','', 'VBM系でもLOMに伴うコストは増えるが、このイベントではlcbinintより小さい。下表は通常APIの実測。秒数だけでなく全実行スレッドのユーザー空間cyclesも計測し、周波数変動と計算量を切り分けた。今回の追加改善を、前回セッションの秒数との差から推測してはいけない。','', '## 最終版の通常API','', '前回版=このタスク開始時のphase tree実装。Newton段階=包囲の根更新とq予測のみ。最終版=さらに動的レンズの点像予測を追加。全77,843時刻、18データセット。9回の交互・順序回転測定、CPU0・1スレッド、float64、atol=rtol=1e-3。構築、コンパイル、ウォームアップ、I/Oを除外しJAX完了を同期した。速度比は各ペアの比の中央値で、別々の中央値の商ではない。','', '| LD | 計算 | 前回版(s) | 最終版(s) | 秒数のペア速度比 | cyclesのペア速度比 | cycles比のbootstrap 95%区間 |','|---|---|---:|---:|---:|---:|---|']
for row in main['rows']:
 lo,hi=row['cycle_gain_bootstrap_95_percentile'];lines.append(f"| {row['profile']} | {row['kind']} | {row['medians']['before__kepler']:.4f} | {row['medians']['candidate__kepler']:.4f} | {row['speedup_before_to_candidate']['kepler']:.3f} | {row['cycle_speedup_before_to_candidate']['kepler']:.3f} | {lo:.3f}–{hi:.3f} |")
lines+=['', 'likelihood_reverseは光源・混合光フラックスを18データセットごとにプロファイルしたスカラー尤度と全14物理パラメータの逆モード勾配。changing_qも尤度＋勾配で、qを変えた提案を評価する。前回レポートでchanging_qを値評価と記したのは誤りで、当時のスクリプトもこの勾配評価だった。実際のHMC/NUTSは実行していない。','', f"測定で得たuser cycles / process CPU timeは約{min(freq):.2f}–{max(freq):.2f} GHz相当。秒数の変化とcyclesの変化を混同しない。cyclesにもキャッシュやメモリ待ちの影響があり、完全な周波数補正ではない。instructionsも併記して計算量を確認した。bootstrapは9回の測定内のばらつきだけを表し、普遍的な性能保証ではない。",'', '## LOMなしに対する追加コスト','', '| LD | 計算 | lcbinint前回版 cycles比 | lcbinint最終版 cycles比 | VBM cycles比 | autodiff VBM cycles比 |','|---|---|---:|---:|---:|---:|']
for row in main['rows']:
 if row['kind']=='changing_q':continue
 ex=next(a for a in external['rows'] if a['profile']==row['profile'] and a['kind']==row['kind']);vbm=ex['cycle_lom_overhead'].get('vbm');ad=ex['cycle_lom_overhead']['autodiff_vbm'];lines.append(f"| {row['profile']} | {row['kind']} | {row['cycle_lom_overhead']['before']:.3f} | {row['cycle_lom_overhead']['candidate']:.3f} | {format(vbm,'.3f') if vbm is not None else '—'} | {ad:.3f} |")
lines+=['', 'LC内の比較とVBM系内の追加コスト測定は別の逐次実行区間。外部実装の速度と同等の物理精度・勾配精度は別問題である。phase1の同じ許容誤差指定ではautodiff VBMとのLD値差が静的最大0.472%、LOMあり最大0.704%あり、同精度のHMC性能順位とは扱わない。MicroJAX/MicroLUXは今回ソースを確認したが、全光度曲線の速度は再測定していない。','', '## 実装から分かった違いと変更','', '1. VBMのBinaryMag2は局所的な四重極・ghost像・惑星域の判定から点源値へ抜け、必要時だけ輪郭を追う。autodiff VBMもこの判定を使い、輪郭上で局所微分を運び、LDでは円環積分を共有する。MicroLUXも同種の局所判定、MicroJAXは解析的multipoleと光源縁のtrace／座標選択を使う。lcbinintは追加の連続非交差包囲と交差時のseed用全コースティク構築を行い、ここにコストが残る。','2. 区間包囲では、古い根中心を2回のNewton更新で新しい四次多項式へ寄せてからRouché包囲を再検証する。検証できなければ全根解法に戻る。同じ診断入力順の全根解法呼び出しは49,454→12,074へ減った。これはAPIの並び替え前の診断driverであり、全体速度の倍率ではない。','3. 臨界曲線の根予測にqの変化を追加した。Q=(m2−phase*z²)(z−a)²+(1−m2)z²なので、dz/dm2=[z²−(z−a)²]/Qz。sの既存予測と組み合わせ、残差と全係数再構成で確認する。','4. 点像の予測は従来sまたは質量が変わると無効になっていた。レンズ式を暗黙微分し、dz+K*dconj(z)=dy+dm1/(conj(z)−a)+dm2/conj(z)+m1*da/(conj(z)−a)²を実逆Jacobianで解くようにした。非物理な2根には適用しない。フレーム変更、大きな変化、特異Jacobianや大きな予測移動は見送り、従来の全根・lens残差検証とcold fallbackを維持する。','', '区間幅を0.03125〜8 rhoへ変更する試作は、広げると包囲が粗くなり細分化や積分へのfallbackが増えた。既定幅の変更は採用していない。局所的な高速化率を全APIの高速化率としては報告しない。','', '## 検証','', '- C++検査合格。動くレンズ・qの変化・q=1フレーム境界で1,600件の独立cold solveとの比較を追加。臨界曲線のq変化とトポロジー境界、30,600個の独立コースティク包含円盤も検査。','- 軌道回帰30 passed。Python全体548 passed / 3 skipped。','- 独立VBM一様円盤／LD環積分との97条件の比較合格。最終版の最大正規化誤差は一様5.9903e-5、LD I 3.4632e-8、MOA-Red 3.2562e-5、V 2.9843e-6。高精度LCと独立参照は最大2.7771e-11。','- 16時刻・LD有無の方向微分、3方向×3刻みの検査合格。全勾配の科学的認証ではない。全時刻の新旧値・Jacobianはraw-parity2.jsonに保存した。','- 最終検証開始からソース・nativeハッシュは不変。既存の無関係な変更と外部リポジトリのdirtyな変更は保持した。','', '## 実際の経路数','', 'routing-counts.jsonに通常APIの静的／LOM経路数と各収束・supportフラグの件数を記録した。有限値やvalue_convergedは全域のsupport認証ではない。','', '| 軌道 | LD | method件数 | value_converged | support_certified |','|---|---|---|---:|---:|', *[f"| {z['orbit']} | {z['profile']} | {z['methods']} | {z['value_converged']} | {z['support_certified']} |" for z in routing], '', '## 同じ光源位置でsだけを変える対照','', 'same_geometry.pyは静的モデルと同じ全光源位置・q・rhoを保持し、sをscalar、定数vector、±1e-12だけ変わるvectorとして公開batch kernelに渡す。これは通常LightCurve全体の別ベンチマークではなく、s依存の診断である。定数vectorはscalarと値がビット一致し、cycles比も約1.000。微小変化vectorは一様で1.251倍、LDありで1.397倍だった。最大値差はそれぞれ3.66e-7、8.49e-7。','', '微小変化だけでも積分経路数は141→158、実LD条件では139→165へ増える。したがって実LOMで141→416へ増えたことを、すべて物理的な接近による増加とも、すべてキャッシュの無駄とも言えない。動的経路の保守的な判定も含まれる。また、±1e-12の対照で得た追加コストを、実イベントの広いs変化へそのまま外挿できない。','', '## 残る課題','', 'LOMなし比2倍以下を達成したと一律には言えない。非交差判定と、実際のコースティク交差時のseed／積分が残る。VBMの判定条件をそのまま移して要求精度が改善したことにはしない。今後は光源近傍だけの交差seed構築を、埋もれた像成分の見落としも含めて検証する必要がある。','', '## 再現資料','', 'finish2.pyが最終ビルド・独立精度・微分・軌道回帰・比較・全Python検査を実行。compare2.py/lc_worker2.pyがLCの交互比較。compare_external_counters.py/external_counter_worker.pyがVBM系の追加コスト。hardware_counters.pyがperf_event_openによる全スレッド計数。source.patch、final-source/、final-native/、provenance.jsonとSHA256SUMSに最終状態を保存した。外部ソースが既存nativeと同一ビルドであることや、最新upstreamであることは主張しない。','']
(e/'REPORT.md').write_text('\n'.join(lines))
subprocess.run(['git','diff','--check'],check=True)
files=[f for f in e.iterdir() if f.is_file() and f.name not in {'SHA256SUMS','finalize.log'}]
for d in ['final-source','phase1-source','before-source','final-native']:files.extend(f for f in (e/d).rglob('*') if f.is_file() and f.suffix in {'.py','.cpp','.hpp','.md','.so'})
(e/'SHA256SUMS').write_text(''.join(f'{sha(f)}  {f.relative_to(e)}\n' for f in sorted(files)))
for line in (e/'SHA256SUMS').read_text().splitlines():h,n=line.split('  ',1);assert sha(e/n)==h,n
print('FINAL SOURCE AND ARTIFACT HASHES VERIFIED',len(files))
print(json.dumps({k:v for k,v in summary.items() if k not in ['comparison','external']},indent=2))
