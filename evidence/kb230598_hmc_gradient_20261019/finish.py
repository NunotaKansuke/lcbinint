from pathlib import Path
import json,hashlib,subprocess,time,math,statistics,platform
p=Path(__file__).resolve().parent
rows=[json.loads(p.joinpath(lib+'_'+profile+'_timing.json').read_text()) for lib in ['lcbinint','autodiff_vbm','microjax','microlux'] for profile in ['uniform','paper_ld']]
vbm=json.loads(p.joinpath('vbm_timings.json').read_text());strict=json.loads(p.joinpath('strict-gradient.json').read_text());fd=json.loads(p.joinpath('full-fd.json').read_text());assert len(rows)==8 and len(vbm)==2 and len(strict)==8 and len(fd)==4
for r in rows+vbm:
 assert r['success'] and len(r['gradient'])==7 and all(math.isfinite(x) for x in r['gradient'])
 assert all(len(x)==7 and all(math.isfinite(z) and z>0 for z in x) for x in r['seconds'].values())
for stage in ['vbm_timing','strict_gradient','full_fd']:
 assert json.loads(p.joinpath(stage+'-exit.json').read_text())['exit_code']==0
for r in rows+vbm:
 r['gradient_overhead']=r['median_seconds']['value_and_gradient']/r['median_seconds']['value']
 r['range_seconds']={k:[min(z),max(z)] for k,z in r['seconds'].items()}
summary={'timings':rows+vbm,'full_fd':fd,'strict_stress_gradient':strict,'gradient_quality_certified':False,'full_hmc_run':False,'comparison_basis':'same requested tolerances; actual errors and gradient agreement differ','initial_monolithic_microlux_ld_gate':json.loads(p.joinpath('gradient_gate-exit.json').read_text())}
p.joinpath('summary.json').write_text(json.dumps(summary,indent=2)+'\n')
lines=['## 定常速度の結果','', '全18系列・77,843点を含む尤度1回の時間。7回の中央値、単位ms。倍率は各プロファイルでのlcbinintの値＋勾配時間を1とした時間比。値の精度が同等だと認定した順位ではない。','', '| 手法 | LDなし 値のみ | LDなし 値＋勾配 | 倍率 | LDあり 値のみ | LDあり 値＋勾配 | 倍率 |','|---|---:|---:|---:|---:|---:|---:|']
for lib in ['lcbinint','autodiff_vbm','microjax','microlux','vbm']:
 pair=[next(r for r in rows+vbm if r['library']==lib and r['profile']==prof) for prof in ['uniform','paper_ld']];cells=[]
 for r in pair:
  med=r['median_seconds'];ref=next(x for x in rows if x['library']=='lcbinint' and x['profile']==r['profile'])['median_seconds']['value_and_gradient'];cells.extend([f"{1000*med['value']:.3f}",f"{1000*med['value_and_gradient']:.3f}",f"{med['value_and_gradient']/ref:.3f}"])
 lines.append('| '+lib+' | '+' | '.join(cells)+' |')
lines+=['','MicroJAXは現行CPU経路のdynamic loopのため逆モードがエラーになり、7方向の前進微分を使った。MicroLUXのLDありは値のみを3バンド別にJITした。バンド別の逆モード微分でも約1.18TBの作業領域を要求して失敗し、実際に計時できた値＋勾配は全尤度への7方向jacfwd。前進微分の1回で値も返す。値のみと微分でコンパイル構成が異なることを明記する。通常VBMは15回の値評価による中央差分の参考費用であり、自動微分と同じ精度だとはしない。','', 'MicroLUX LDありの一括JITは小規模144点でも8GiBの監視上限を越えて停止した。観測したピークRSSは '+str(summary['initial_monolithic_microlux_ld_gate']['peak_rss'])+' byte（監視間隔2秒で上限を超過後に停止）。この失敗を削除せず、別バンドJITを試し、逆モードの巨大配列要求も記録したうえで前進微分に切り替えた。許容誤差・光度モデル・入力点を減らしていない。','', '初回呼び出しはコンパイルを含むため定常時間に含めない。個別JSONの value_first_seconds / gradient_first_seconds が初回時間。各ステージの *-exit.json がRSSと終了状態。','', '## 勾配の検証結果','', '差分の指標は abs(AD-FD)/max(1,abs(AD),abs(FD))。1未満の方向微分に対する数値を百分率の相対誤差と解釈しない。3方向すべての最大値を各刻みで示す。全て同じ7変数とseed117。','', '| 全データの手法・LD | h=1e-4 | h=1e-5 | h=1e-6 |','|---|---:|---:|---:|']
for r in fd:
 metrics=[]
 for h in [1e-4,1e-5,1e-6]:
  samples=[x for x in r['directions'] if x['h']==h];field='same_gradient_engine_scaled_error' if r['library']=='lcbinint' else 'scaled_error';metrics.append(f"{max(x[field] for x in samples):.5g}")
 lines.append('| '+r['library']+' '+r['profile']+' | '+' | '.join(metrics)+' |')
gate=json.loads(p.joinpath('gradient-gate.json').read_text())
lines+=['','初期144点サブセットの h=1e-4 における3方向の最大差分指標:', '', '| 手法 | LD | 最大指標 |', '|---|---|---:|']
for r in gate:
 metric=max(x['relative_error'] for x in r['directional_fd_sweep'] if x['h']==1e-4);lines.append('| '+r['library']+' | '+r['profile']+' | '+f'{metric:.5g}'+' |')
lines+=['','MicroJAXのLDなし、autodiff-vbmの両条件などで値の中央差分との不一致を観測した。これはこの条件の実測結果であり、原因を特定済みの微分実装バグとは呼ばない。MicroLUX LDありの初期一括構成はメモリ停止したのでこの表に数値を捏造しない。全データの前進微分構成では有限勾配と速度を確認したが、その構成での追加の差分照合は行っていない。','']
lines+=['','全データの表では、lcbinintは微分経路自身が返す値を差分に使用した。値のみ経路への差分もraw JSONに残す。3方向×3刻み、単一のパラメータ点の検証であり、全パラメータ領域やHMCの受容率を検証したものではない。','', '不一致の大きかった時刻付近も各系列に追加したサブセットでは、tol=rtol=1e-5/1e-7に対する勾配と差分を strict-gradient.json に保存した。値が有限であることと勾配精度・HMC適性の認定は別で、gradient_quality_certified=false を維持する。','', '## 完了状態','', '不一致検証、8条件の自動微分速度、通常VBMの2条件の参考費用、厳しい設定8条件、全データ4条件の差分検証を完了。HMC/NUTSは未実行。製品ソースは変更していない。']
lines+=['', '## 許容誤差を厳しくした183点の検証', '', '| 手法 | LD | tol=rtol | h=1e-4 最大差分指標 | h=1e-5 | h=1e-6 |', '|---|---|---:|---:|---:|---:|']
for r in strict:
 field='same_gradient_engine_scaled_error' if r['library']=='lcbinint' else 'scaled_error';metrics=[max(x[field] for x in r['directions'] if x['h']==h) for h in [1e-4,1e-5,1e-6]];lines.append('| '+r['library']+' | '+r['profile']+' | '+str(r['tolerance'])+' | '+' | '.join(f'{x:.5g}' for x in metrics)+' |')
lines+=['', '今回の全データのlcbinintはh=1e-5の3方向で、LD有無とも最大約6e-7の相対差だった。autodiff-vbmは1e-3の全データで差分との不一致が大きかった。小サブセットでは1e-7へ厳しくすると差が縮むが、全データで厳しい設定の速度・勾配精度を揃えた比較は未実施。今回の同じ要求tolの速度だけを、同等のHMC精度における優劣として使わない。', '', 'MicroLUX LDありの保存済みHLOは、試みた逆モードのグラフだったため attempted_reverse_gradient_hlo として区別した。実測した前進微分のHLOではなく、このグラフを実行済み微分経路の根拠にはしない。元のメタデータも original_record.json に保存し、構成ラベルを訂正した。']
report=p.joinpath('REPORT.md').read_text();report=report.replace('実測結果は以下の計測完了後に集計する。','実測結果は後半の「定常速度の結果」に記載。');p.joinpath('REPORT.md').write_text(report+'\n'+'\n'.join(lines)+'\n')
before=json.loads(p.joinpath('provenance-before.json').read_text());checked=[]
for x in before['external_checks']:
 actual=hashlib.sha256(Path(x['path']).read_bytes()).hexdigest();assert actual==x['expected'];checked.append({'path':x['path'],'sha256':actual})
loaded_checks={}
for provenance in (p.parents[1]/'evidence/kb230598_static_native_api_comparison_20261019/shards').glob('*/provenance.json'):
 for name,item in json.loads(provenance.read_text())['loaded_modules'].items():
  if name.startswith(('lcbinint','lcbinint_jax')):
   actual=hashlib.sha256(Path(item['path']).read_bytes()).hexdigest();assert actual==item['sha256'],item['path'];loaded_checks[item['path']]=actual
p.joinpath('lcbinint_source_checks.json').write_text(json.dumps(loaded_checks,indent=2)+'\n')
files={str(x.relative_to(p)):hashlib.sha256(x.read_bytes()).hexdigest() for x in p.glob('*.py')};files['photometry.npz']=hashlib.sha256(p.joinpath('photometry.npz').read_bytes()).hexdigest();p.joinpath('provenance-after.json').write_text(json.dumps({'verified_external_files':checked,'script_and_input_sha256':files,'finished_unix':time.time(),'host':platform.node(),'tracked_status_unchanged':before['tracked_status']==subprocess.check_output(['git','status','--short','--untracked-files=no'],text=True)},indent=2)+'\n')
p.joinpath('completion.json').write_text(json.dumps({'generation_complete':True,'artifacts_complete':True,'diagnostics_complete':True,'scientific_acceptance':False,'hmc_sampler_run':False,'differentiable_conditions':8,'central_difference_reference_conditions':2,'strict_stress_conditions':8,'full_fd_conditions':4},indent=2)+'\n')
print('completed',len(rows),len(vbm),len(strict),len(fd));print('\n'.join(lines[:11]))
