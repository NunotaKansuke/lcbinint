import pathlib,json,statistics,csv,math,hashlib,subprocess,shutil,re
P=pathlib.Path(__file__).resolve().parent
BASE=['regular','contact','large','asymmetric','planet','far']
rows=[];index={}
for phase in ['pilot','sweep','refinement','matched','stress']:
 for f in sorted((P/phase).glob('*.json')):
  if f.name=='manifest.json':continue
  r=json.loads(f.read_text());r['phase']=phase;r['artifact']=str(f.relative_to(P));rows.append(r)
  index[(phase,r['case'],r['limb'],r['engine'],r['bins'],r['tolerance'])]=r
get=lambda phase,c,u,e,n=0,t=1e-7:index[phase,c,u,e,n,t]
def val(r):return r['samples'][0]['mu'] if r['samples'] else None
def warm(r):return statistics.median(s['seconds'] for s in r['samples'][1:]) if len(r['samples'])>1 else None
def fmt(x,precision=3):return '—' if x is None else f'{x:.{precision}g}'
def table(headers,data):return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(map(str,row))+' |' for row in data])
flat=[]
for r in rows:
 d={k:r[k] for k in ['phase','case','limb','engine','bins','tolerance','status','artifact']}
 v=r['samples'][0] if r['samples'] else {}
 d.update(mu=val(r),converged=v.get('converged'),estimated_error=v.get('error_estimate'),stop=v.get('stop'),samples=len(r['samples']),cold_seconds=v.get('seconds'),warm_median_seconds=warm(r),preparation_seconds=v.get('preparation_seconds'),nodes=v.get('nodes'),quad=v.get('quad'),boxes=v.get('boxes'))
 flat.append(d)
with (P/'summary.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=flat[0].keys());w.writeheader();w.writerows(flat)
summary=dict(jobs=len(rows),timed_calls=sum(len(r['samples']) for r in rows),process_failures=[dict(case=r['case'],limb=r['limb'],phase=r['phase'],engine=r['engine'],status=r['status'],tolerance=r['tolerance']) for r in rows if r['status']!='ok'])
summary['algebraic_unsupported_stress']=[dict(case=r['case'],limb=r['limb'],stop=r['samples'][0]['stop']) for r in rows if r['phase']=='stress' and r['engine']=='algebraic' and not r['samples'][0]['converged']]
summary['matched_flood_converged']=sum(r['samples'][0]['converged'] for r in rows if r['phase']=='matched')
summary['matched_flood_total']=sum(r['phase']=='matched' for r in rows)
uniform_diffs=[];tolerance_diffs=[];interval_conflicts=[]
for c in BASE:
 for u in (0.,.5):
  a=get('sweep',c,u,'algebraic');b=get('refinement',c,u,'algebraic',t=1e-9);v=get('sweep',c,u,'vbm');f=get('matched',c,u,'flood',2048)
  if u==0:uniform_diffs.append(abs(val(a)-val(v)))
  tolerance_diffs.append(abs(val(a)-val(b)))
  aa=a['samples'][0];ff=f['samples'][0]
  if ff['converged'] and abs(aa['mu']-ff['mu'])>aa['error_estimate']+ff['error_estimate']:
   interval_conflicts.append(dict(case=c,limb=u,algebraic=aa['mu'],flood=ff['mu'],difference=abs(aa['mu']-ff['mu']),algebraic_estimate=aa['error_estimate'],flood_estimate=ff['error_estimate']))
summary.update(max_uniform_algebraic_vbm_difference=max(uniform_diffs),max_algebraic_tolerance_change=max(tolerance_diffs),nonoverlapping_converged_estimates=interval_conflicts)
(P/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
text='''# Triple direct-point integration comparison

光度曲線 API は使用していない。9 個の一点設定について、一様光源と線形周辺減光 u=0.5 を試した。どの実装も正解とは仮定しない。差は実装間の差であり、真の誤差ではない。

## 測定条件

- Intel Xeon Gold 6530 の CPU 0 に固定、同時に 1 プロセス。OMP/BLAS/MKL は 1 thread。VBMicrolensing 5.5、Singlepoly。
- 原点・軸の規約の差を避け、同一の実レンズ位置 3 個、総和 1 の質量、source x/y/rho を渡す。角度と距離は全て総質量 Einstein radius 単位。入力とハッシュは各 phase の manifest.json、対応する s,q,q2 等は canonical-inputs.json。
- algebraic は `triple::integrate<false>` を直接呼ぶ。通常欄は毎回の支持境界探索を含む。prepared 欄は同じ x,y,rho,レンズ配置に対する検証済み支持計画を再利用し、その作成時間を別保存する。別の光源位置にこの再利用時間を適用できない。
- floodfill は `FiniteSourceMagnifier::triple_mag` に Cartesian finite_mode=1、point/hex 無効、automatic_source_bins=false を指定。point-source seed 用評価は時間に含む。全 flood 行で実際の method=2 を確認した。粗い格子との誤差比較と、当該 API 内部の支持・種探索も含む。source_bins は格子解像度パラメータで、全平面の単純な N×N pixel 数ではない。
- VBM は点光源/hex router の MultiMag2 を使わず、一様光源は MultiMag、周辺減光は MultiMagDark。Tol と引数 tolerance を一致させ、RelTol=0。VBM は返り値に収束フラグや誤差推定を公開しないため、有限値を収束証明とは扱わない。
- geometry オブジェクト生成・Python import・プロセス起動・I/O は計時外。初回は cold として別保存。下表は同一プロセス 3 回のうち初回を除いた 2 回の中央値。floodfill は初回の caustic cache、VBM は初回の内部準備を経た時間。algebraic の通常欄は支持計画を毎回作り直す。prepared の準備時間は CSV/JSON を参照。
- main 比較は全実装 absolute tolerance=1e-7, relative tolerance=0。floodfill は解像度上限を固定しているため、この要求を満たせない結果もそのまま残す。速度だけで同精度と解釈しない。
- pilot では一様光源 tol=1e-5 / flood32、sweep では tol=1e-7 / flood64,128 (flood のみ tol=1e-5)、refinement では algebraic1e-9・VBM1e-6/1e-8・flood256/512/1024(tol1e-5)、matched では flood1024/2048(tol1e-7)。1 job 45 秒・仮想メモリ 4 GiB 上限。全 run は完了、timeout child は終了させた。

## 一様光源の実測時間

単位 ms。各行の algebraic と VBM の設定は同じ absolute tolerance=1e-7。

'''
def timings(u):
 data=[]
 for c in BASE:
  a=get('sweep',c,u,'algebraic');p=get('sweep',c,u,'prepared');v=get('sweep',c,u,'vbm');f=get('matched',c,u,'flood',2048)
  data.append([c,fmt(warm(a)*1e3,4),fmt(warm(p)*1e3,4),fmt(warm(v)*1e3,4),fmt(warm(f)*1e3,4),'yes' if f['samples'][0]['converged'] else 'no'])
 return table(['case','algebraic total','algebraic prepared','VBM','flood2048','flood reported converged'],data)
text+=timings(0.)+'\n\n通常の algebraic は、この 6 点では VBM より約 16–350 倍遅い。支持探索を再利用した prepared でも約 6–36 倍遅い。惑星質量比の点では総時間約 1.6 s に対して積分自体約 28 ms で、支持探索が支配する。これは同一 epoch の再利用効果であり、異なる位置の列への普遍的な速度向上ではない。\n\n## 周辺減光 u=0.5 の実測時間\n\n'+timings(.5)+'\n\n接触付近・大きな光源・非対称配置では algebraic が VBM より速い。ただし、この領域で値の差も残るため、同じ真の誤差を達成した速度比較とは確定できない。\n\n## 値の一致と設定依存性\n\n'
data=[]
for c in BASE:
 a=get('sweep',c,0.,'algebraic');v=get('sweep',c,0.,'vbm');f=get('matched',c,0.,'flood',2048)
 al=get('sweep',c,.5,'algebraic');vl=get('sweep',c,.5,'vbm')
 data.append([c,fmt(val(a),13),fmt(abs(val(a)-val(v))),fmt(abs(val(a)-val(f))),fmt(abs(val(al)-val(vl)))])
text+=table(['case','algebraic uniform mu','abs(A−VBM) uniform','abs(A−flood2048) uniform','abs(A−VBM) u=0.5'],data)
text+=f'\n\n一様光源での A−VBM の絶対差は最大 {max(uniform_diffs):.3g}。algebraic の atol1e-7→1e-9 の変化は、一様/周辺減光を含む 12 問題で最大 {max(tolerance_diffs):.3g}。これらは設定依存性の確認であり、真値に対する証明ではない。\n\n'
text+='VBM の u=0.5, tol1e-8 は contact と large で 45 秒 timeout、返り値なし。他の 1e-8 計測・全 timeout は raw に残した。tol を小さくした差分だけを誤差保証とは扱わない。\n\n'
text+='floodfill は 32→64→128→256→512→1024→2048 を比較。値・誤差推定・収束判定は単調でない。例：\n\n'
data=[]
for n,phase,t in [(32,'pilot',1e-5),(64,'sweep',1e-5),(128,'sweep',1e-5),(256,'refinement',1e-5),(512,'refinement',1e-5),(1024,'refinement',1e-5),(2048,'matched',1e-7)]:
 r=get(phase,'regular',0.,'flood',n,t);s=r['samples'][0];data.append([n,fmt(val(r),14),fmt(s['error_estimate']),s['converged'],t])
text+=table(['bins','regular uniform mu','estimated error','reported converged','requested atol'],data)
text+=f'\n\nmatched の floodfill は {summary["matched_flood_converged"]}/{summary["matched_flood_total"]} 設定で収束判定。収束判定のある行でも、双方の誤差推定区間が重ならない例がある：\n\n'
data=[[i['case'],i['limb'],fmt(i['difference']),fmt(i['algebraic_estimate']),fmt(i['flood_estimate'])] for i in interval_conflicts]
text+=table(['case','u','abs(A−flood)','A estimated error','flood estimated error'],data)
text+='\n\n少なくとも推定値同士は整合しない。誤差推定は厳密な区間保証ではなく、この観測だけからどちらの値が誤りかは決めない。\n\n## 対称性と失敗例\n\n'
data=[]
for c in ['contact_rotated','collinear','symmetric']:
 for u in (0.,.5):
  a=get('stress',c,u,'algebraic');v=get('stress',c,u,'vbm');f=get('stress',c,u,'flood',1024)
  data.append([c,u,fmt(val(a),13),a['samples'][0]['stop'],fmt(val(v),13),fmt(val(f),13)])
text+=table(['case','u','algebraic mu','algebraic stop','VBM mu','flood1024 mu'],data)
text+='\n\ncontact_rotated は contact を角度0.7 rad 回転し、0.3−0.2i 平行移動した同じ物理配置。対応する値の絶対変化：\n\n'
data=[]
for u in (0.,.5):
 dif=[]
 for e,n in [('algebraic',0),('vbm',0),('flood',1024)]:dif.append(fmt(abs(val(get('stress','contact_rotated',u,e,n))-val(get('matched' if e=='flood' else 'sweep','contact',u,e,n)))))
 data.append([u]+dif)
text+=table(['u','algebraic','VBM','flood1024'],data)
text+='\n\nsymmetric は等質量の正三角形・中心光源 rho=0.1。algebraic は一様/周辺減光とも `lens_radius_event` で有限値を返せなかった。イベント探索は完了しているが、正準座標系で 2 レンズの半径が 1 ULP 異なり、その間の極薄パネルの代表半径がレンズ半径ガードに当たる。`diagnose.cpp` / `symmetric-diagnosis.json` に同じ入力での再現を保存。今回の比較中にアルゴリズムは変更していない。これは今の支持/パネル境界処理の具体的な未対応例であり、NaN を隠して成功扱いしていない。\n\n## 補助的な独立求積\n\n前段で保存済みの原写像の GK61 求積（contact/regular/large/asymmetric）も確認した。対象 source の全ハッシュが当時と一致し、ログ自身の SHA256 も当時の manifest と一致する。今回の速度表には混ぜていない。GK と algebraic の周辺減光値は約 2e-11 以下で一致する。ただし GK は角方向 topology と支持イベント計画を共有するため、支持取りこぼしに対する独立検証ではない。元ログと manifest の provenance は `prior-reference-check.json` に保存。\n\n## 保存物と再現\n\n'
text+=f'- {len(rows)} jobs、{summary["timed_calls"]} 回の完了した timed call。timeout は 2 jobs。全 finite-source 未収束・未対応・timeout を含む。\n'
text+='''- 各 phase/*.json: commands、要求設定、全反復、誤差推定、status、診断、時間。*.stdout は未加工の子プロセス出力。
- summary.csv / summary.json: 集計。canonical-inputs.json: raw geometry と primary-axis の x,y,rho,s,q,q2,sep2,ang。
- point.cpp / build.sh: 直接 C++ API の比較 harness。run.py: 逐次実行・時間上限・VBM 呼び出し。phase/run-source.py は実行時 script の保存版。
- source-state.patch / source-snapshot.tar.gz / provenance.json: 作業中ソース、build flags、バイナリ・入力・結果のハッシュ。既存の未コミット変更を含む状態を記録し、変更・削除していない。
- 再現: checkout root で `bash evidence/triple_point_benchmark_20261024/build.sh`。保存版 runner を使う場合は当該 run-source.py を benchmark ディレクトリへコピーして実行する（__file__ に基づき出力先が決まる）。現在の `run.py matched` / `run.py stress` は保存済み行を再利用する。独立に再実行するには別の出力先へ runner と harness を用意する。

次に改善するなら、惑星質量比での支持探索コスト、等半径レンズのパネル境界処理、floodfill の推定誤差と格子位相依存性が具体的な対象になる。周辺減光の VBM 差は、annuli/contour の双方を分離した追加診断が必要。
'''
(P/'REPORT.md').write_text(text)
print(json.dumps(summary,indent=2))
