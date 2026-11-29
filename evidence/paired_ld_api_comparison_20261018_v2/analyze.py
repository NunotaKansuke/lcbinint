"""Equal-geometry median ratios, matched LD effects, quality and IQR plots."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import argparse
import hashlib
import json
import math
import csv
import ast
import warnings
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
LIBS=['vbm','microlux','microjax','autodiff_vbm','lcbinint']
LABEL={'vbm':'VBMicrolensing','microlux':'MicroLUX','microjax':'MicroJAX','autodiff_vbm':'autodiff-vbm','lcbinint':'lcbinint'}
PROFILES=['uniform','linear_ld05']
PARAM_ORDER=['log_s','log_q','u0','alpha_rad','log_rho','log_tE','t0']
helper_path=ROOT/'evidence/library_comparison_rerun_20261018/benchmark.py'
helper_names={'get_value_consensus','value_deviation','gradient_consensus','gradient_deviation','finite_number'}
helper_nodes=[n for n in ast.parse(helper_path.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in helper_names]
exec(compile(ast.Module(body=helper_nodes,type_ignores=[]),str(helper_path),'exec'))


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def spread(values):
    a=np.asarray(values,dtype=float);a=a[np.isfinite(a)]
    if not a.size:return {'n':0,'median':None,'q25':None,'q75':None,'min':None,'max':None}
    return {'n':int(a.size),'median':float(np.median(a)),'q25':float(np.quantile(a,.25)),'q75':float(np.quantile(a,.75)),'min':float(a.min()),'max':float(a.max())}
def fmt(s):
    if not s['n']:return '—'
    return f"{s['median']:.2f}× [{s['q25']:.2f}, {s['q75']:.2f}]"
def finite_relative_span(stack):
    first=stack[:1];mask=np.isfinite(stack)&np.isfinite(first)
    diff=np.zeros_like(stack);np.divide(np.abs(stack-first),np.maximum(np.abs(first),1e-12),out=diff,where=mask)
    return float(diff[mask].max()) if mask.any() else None

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--partial',action='store_true');args=parser.parse_args()
    cohort=json.loads((HERE/'inputs.json').read_text());manifest=json.loads((HERE/'manifest.json').read_text())
    ids=[c['id'] for c in cohort['cases']];records={};quality={};details={};errors=[]
    expected_versions=None;phases=0;completed=0
    allowed={'point_source','hexadecapole','seeded_radial_frontier_nested_fejer'}
    for case in cohort['cases']:
        name=case['id'];n=len(case['times']);records[name]={};quality[name]={};details[name]={}
        for lib in LIBS:
            path=HERE/'shards'/name/lib
            if not (path/'result.json').exists():continue
            result=json.loads((path/'result.json').read_text())
            assert result['input_sha256']==manifest['input_sha256']
            assert result['worker_sha256']==manifest['worker_sha256']
            assert result['base_helper_sha256']==manifest['helper_sha256']
            assert result['native_lcbinint_sha256']==manifest['native_sha256']
            assert result['params']==case['params'] and result['profiles']==cohort['profiles']
            assert result['cpu_affinity']==manifest['cpu_affinity']
            if expected_versions is None:expected_versions=result['software_versions']
            assert result['software_versions']==expected_versions
            modes=['value'] if lib=='vbm' else ['value','gradient'];q={};med={};completed+=1
            with np.load(path/'raw.npz',allow_pickle=False) as raw:
                np.testing.assert_array_equal(raw['times'],np.asarray(case['times']))
                for profile in PROFILES:
                    for mode in modes:
                        key=profile+'/'+mode;tag=key.replace('/','__');t=result['timing'][key]
                        samples=np.asarray(t['steady_samples_ms']);assert samples.shape==(7,) and np.all(np.isfinite(samples)) and np.all(samples>0)
                        assert len(result['round_order'])==7
                        assert all(sorted(order)==sorted(result['timing']) for order in result['round_order'])
                        assert t['steady_median_ms']==float(np.median(samples))
                        values=raw['value__'+tag];vstack=raw['value_samples__'+tag]
                        assert values.shape==(n,) and vstack.shape==(7,n)
                        med[key]=t['steady_median_ms'];phases+=1
                        q[key]={'finite_values_last':int(np.isfinite(values).sum()),'value_count':n,'all_repeated_values_finite':bool(np.isfinite(vstack).all()),'relative_value_repeat_span':finite_relative_span(vstack)}
                        if mode=='gradient':
                            g=raw['gradient__'+tag];gs=raw['gradient_samples__'+tag]
                            assert g.shape==(n,7) and gs.shape==(7,n,7)
                            q[key].update(finite_gradient_components_last=int(np.isfinite(g).sum()),gradient_component_count=g.size,all_repeated_gradients_finite=bool(np.isfinite(gs).all()))
                        if lib=='lcbinint':
                            status=raw['status__'+tag];converged=raw['value_converged__'+tag]
                            unique,counts=np.unique(status,return_counts=True)
                            q[key].update(status_counts={str(int(k)):int(v) for k,v in zip(unique,counts)},value_converged=int(converged.sum()))
                            if mode=='gradient':q[key]['gradient_valid_components']=int(raw['gradient_valid__'+tag].sum())
                    if lib=='lcbinint':
                        backends=np.unique(raw[f'diagnostic__{profile}__integrator_backend']).tolist()
                        assert set(backends)<=allowed
                        q[profile+'/gradient']['backends']=backends
                    if lib!='vbm':
                        value=raw[f'value__{profile}__value'];fused=raw[f'value__{profile}__gradient'];mask=np.isfinite(value)&np.isfinite(fused)
                        q[profile+'/gradient']['max_relative_value_mode_difference']=float(np.max(np.abs(value[mask]-fused[mask])/np.maximum(np.abs(value[mask]),1e-12))) if mask.any() else None
                # Value disagreement is descriptive, not an independent accuracy reference.
            records[name][lib]={'medians_ms':med,'samples_ms':{k:t['steady_samples_ms'] for k,t in result['timing'].items()},'first_call_ms':{k:t['first_call_ms'] for k,t in result['timing'].items()}}
            quality[name][lib]=q
        if len(records[name])!=5:errors.append({'geometry':name,'missing_libraries':[lib for lib in LIBS if lib not in records[name]]})
    for case in cohort['cases']:
        name=case['id'];n=len(case['times'])
        for profile in PROFILES:
            values={};gradients={}
            for lib in records[name]:
                with np.load(HERE/'shards'/name/lib/'raw.npz',allow_pickle=False) as raw:
                    values[lib]=raw[f'value__{profile}__value']
                    if lib!='vbm':
                        g=raw[f'gradient__{profile}__gradient'].copy()
                        good=np.isfinite(raw[f'value__{profile}__gradient'])[:,None]
                        if lib=='lcbinint':good=good & raw[f'gradient_valid__{profile}__gradient']
                        gradients[lib]=np.where(good,g,np.nan)
            consensus,_=get_value_consensus(values,n)
            gc,_=gradient_consensus(gradients,n)
            for lib,value in values.items():
                q=quality[name][lib][profile+'/value']
                q['vs_family_consensus']=value_deviation(value,consensus)
                mask=np.isfinite(value)&np.isfinite(consensus)
                q['vs_family_consensus']['max_rel']=float(np.max(np.abs(value[mask]-consensus[mask])/np.maximum(np.abs(consensus[mask]),1e-12))) if mask.any() else None
            for lib,g in gradients.items():quality[name][lib][profile+'/gradient']['vs_gradient_consensus']=gradient_deviation(g,gc)
    complete=completed==60 and phases==216 and not errors
    if not args.partial:assert complete,(completed,phases,errors)
    # One shared finite-output cohort for BOTH LD profiles and BOTH API modes.
    # lcbinint's final gradient-valid flag is required; support certification is reported separately.
    common=[]
    for name in ids:
        if len(records[name])!=5:continue
        good=True
        for lib in LIBS:
            for profile in PROFILES:
                for mode in (['value'] if lib=='vbm' else ['value','gradient']):
                    q=quality[name][lib][profile+'/'+mode]
                    good &= q['all_repeated_values_finite']
                    if mode=='gradient':good &= q['all_repeated_gradients_finite']
                    if lib=='lcbinint' and mode=='gradient':good &= q['gradient_valid_components']==q['gradient_component_count']
        if good:common.append(name)
    cross={};overhead={};ld_cost={};per_case={}
    for name in ids:
        per_case[name]={'ratios_vs_lcbinint':{},'gradient_overhead':{},'ld_cost':{}}
        r=records[name]
        if 'lcbinint' in r:
            for profile in PROFILES:
                for mode in ['value','gradient']:
                    key=profile+'/'+mode
                    for lib in LIBS:
                        if lib not in r or key not in r[lib]['medians_ms']:continue
                        ratio=r[lib]['medians_ms'][key]/r['lcbinint']['medians_ms'][key]
                        per_case[name]['ratios_vs_lcbinint'][lib+'/'+key]=ratio
        for lib,data in r.items():
            for profile in PROFILES:
                if lib=='vbm':continue
                samples=data['samples_ms'];ratio=np.asarray(samples[profile+'/gradient'])/np.asarray(samples[profile+'/value'])
                per_case[name]['gradient_overhead'][lib+'/'+profile]=float(np.median(ratio))
            for mode in (['value'] if lib=='vbm' else ['value','gradient']):
                samples=data['samples_ms'];ratio=np.asarray(samples['linear_ld05/'+mode])/np.asarray(samples['uniform/'+mode])
                per_case[name]['ld_cost'][lib+'/'+mode]=float(np.median(ratio))
    for selection,names in [('all_executions',ids),('common_finite_valid_candidates',common)]:
        cross[selection]={};overhead[selection]={};ld_cost[selection]={}
        for profile in PROFILES:
            for mode in ['value','gradient']:
                for lib in LIBS:
                    if lib=='vbm' and mode=='gradient':continue
                    key=lib+'/'+profile+'/'+mode
                    vals=[per_case[name]['ratios_vs_lcbinint'][key] for name in names if key in per_case[name]['ratios_vs_lcbinint']]
                    cross[selection][key]=spread(vals)
        for lib in LIBS:
            for profile in PROFILES:
                key=lib+'/'+profile
                if lib!='vbm':overhead[selection][key]=spread([per_case[name]['gradient_overhead'][key] for name in names if key in per_case[name]['gradient_overhead']])
            for mode in (['value'] if lib=='vbm' else ['value','gradient']):
                key=lib+'/'+mode;ld_cost[selection][key]=spread([per_case[name]['ld_cost'][key] for name in names if key in per_case[name]['ld_cost']])
    group_config=json.loads((HERE/'cohort_groups.json').read_text())['groups']
    assert sorted(x for members in group_config.values() for x in members)==sorted(ids)
    grouped={}
    for group,members in group_config.items():
        grouped[group]={}
        for selection,selected in [('all_executions',ids),('common_finite_valid_candidates',common)]:
            names=[name for name in members if name in selected]
            entry={'geometry_ids':names,'planned_group_size':len(members),'ld_cost':{},'gradient_overhead':{}}
            for metric in ['ld_cost','gradient_overhead']:
                keys=set().union(*(set(per_case[name][metric]) for name in names)) if names else set()
                for key in keys:entry[metric][key]=spread([per_case[name][metric][key] for name in names if key in per_case[name][metric]])
            grouped[group][selection]=entry
    summary={'measurement_complete':complete,'geometry_count':12,'profiles':cohort['profiles'],'epochs_per_profile':sum(len(c['times']) for c in cohort['cases']),'completed_geometry_library_pairs':completed,'api_phases':phases,'timed_calls':phases*7,'common_finite_valid_geometry_ids':common,'excluded_from_common_cohort':[name for name in ids if name not in common],'case_weights':'one per geometry, no epoch/time weighting','cross_library_ratio_definition':'per geometry: median(time_other)/median(time_lcbinint); then equal-geometry median and q25/q75','paired_cost_definition':'per geometry: median of 7 round-matched time ratios; then equal-geometry median and q25/q75','ratio_vs_lcbinint':cross,'gradient_overhead':overhead,'ld_cost':ld_cost,'per_geometry':per_case,'timings':records,'grouped_statistics':grouped,'quality':quality,'errors':errors,'software_versions':expected_versions,'source_hashes':{'inputs':digest(HERE/'inputs.json'),'worker':digest(HERE/'worker.py'),'analysis':digest(__file__),'cohort_groups':digest(HERE/'cohort_groups.json')}}
    (HERE/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    for file,sha in manifest['python_source_sha256'].items():assert digest(ROOT/file)==sha
    assert digest(ROOT/'build-route-unified/lcbinint/_lcbinint.cpython-310-x86_64-linux-gnu.so')==manifest['native_sha256']
    external=json.loads((HERE/'external-provenance.json').read_text())
    roots={'microlux':Path('/rogue1_8/nunota/microlux'),'microjax':Path('/rogue1_8/nunota/microjax'),'autodiff_vbm':Path('/rogue1_8/nunota/moasarc-ecosystem/integration/autodiff-vbm')}
    for lib,data in external.items():
        for file,sha in data['source_and_native_sha256'].items():assert digest(roots[lib]/file)==sha,(lib,file)
    (HERE/'validation.json').write_text(json.dumps({'coverage_complete':complete,'identity_and_shapes_passed':True,'paired_profiles_have_identical_geometry_and_epochs':True,'geometry_library_pairs':completed,'api_phases':phases,'samples_per_phase':7,'scientific_accuracy_certified':False,'common_candidate_geometry_count':len(common),'source_and_native_unchanged':True},indent=2)+'\n')
    fields=['case','n_epochs','profile','mode','common_finite_valid_candidate']+[lib+suffix for lib in LIBS for suffix in ['_median_ms','_time_over_lcbinint']]
    with (HERE/'case_ratios.tsv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,delimiter='\t',lineterminator='\n');writer.writeheader()
        for case in cohort['cases']:
            name=case['id']
            for profile in PROFILES:
                for mode in ['value','gradient']:
                    row={'case':name,'n_epochs':len(case['times']),'profile':profile,'mode':mode,'common_finite_valid_candidate':name in common}
                    for lib,data in records[name].items():
                        row[lib+'_median_ms']=data['medians_ms'].get(profile+'/'+mode)
                        row[lib+'_time_over_lcbinint']=per_case[name]['ratios_vs_lcbinint'].get(lib+'/'+profile+'/'+mode)
                    writer.writerow(row)
    report(summary,cohort)
    if complete:plot(summary)
    print(json.dumps({'complete':complete,'pairs':completed,'phases':phases,'common_finite_valid_geometries':common,'missing':errors}))

def report(s,cohort):
    common=s['common_finite_valid_geometry_ids'];rows=['# LDを対にした光度曲線APIの倍率比較','',
    '各ケースの幾何・時刻列を固定し、LD=0（uniform）とlinear LD=0.5の両方で測定した。同一幾何内のパラメータ・時刻列・点数は完全に同じ。元の10種類の幾何・時刻列を残し、close planetaryとequal massを追加した12ケース。broad_sourceとnear_double_rootは同じlens/trajectoryパラメータだが時刻列が異なる別workloadであり、12個の独立なlens配置を意味しない。大光源のLD=0.9は今回の主比較に混ぜない。','',
    '**主統計は、幾何ごとの倍率の中央値 [第1四分位, 第3四分位]。各幾何の重みは1で、時刻数や計算時間による重み付け・合計時間での順位付けはしない。IQRは選んだ幾何間のばらつきであり、計測誤差や母集団の信頼区間ではない。**','',
    f"測定完了: {s['measurement_complete']}。幾何×library {s['completed_geometry_library_pairs']}/60、API条件 {s['api_phases']}/216、各条件7回。1 CPU、float64、公開されているAPIではatol=rtol=1e-3。MicroJAX CPU APIは固定設定でtolを指定できない。VBM 5.6.1は値のみ、autodiff-vbmはVBM 5.5 family。",'',
    '## 測定境界','',
    '各幾何で2つのLD profileと値／値＋全7微分を最初に呼び、初回時間を別記録した。さらに1回ずつ計測外でwarmupした後、4条件（VBMは2条件）の順序を巡回・反転して7 round測定。JAX出力は同期してから時計を止める。同期処理はJAXの3 libraryだけに限定し、同期不要なnative返却値は走査しない。モデル生成、入力配列生成、解析用の微分座標変換は時計の外。定常時間には同じ入力でのAPI内部cache再利用を含む。幾何3件を1 workerにまとめ、同じshapeのJIT graphは再利用する。first_graph_for_shape_profileと初回時間を別々に保存してあり、初回時間をcompileだけの時間とは解釈しない。','',
    '比較するJacobianの列は log_s, log_q, u0, alpha_rad, log_rho, log_tE, t0。MicroLUX/MicroJAXは元のVBM alphaへπを足して同じ軌跡へ変換。lcbinintは整理済みの通常LightCurve APIでdefault algebraic_boundaryを使い、値と微分を同じcontrollerで評価する。','',
    '## 共通の有限候補での倍率','',
    f"全5 library、両LD、両モードで全7回の値が有限、微分APIの全成分が有限、lcbinintの最終gradient_validが全成分trueの幾何を共通集合にした（{len(common)}/12）。uniformとLDありで同じ集合を使う。**これは独立精度認証でもsupport認証でもない。**",'',
    '含む幾何: '+', '.join(common)+'.','',
    '除外した幾何（全実行の表とケース別表には残す）: '+', '.join(s['excluded_from_common_cohort'])+'.','']
    def cross_table(selection):
        rows.extend(['倍率 = 相手の時間 / lcbinintの時間。1より大きければlcbinintがその倍率だけ速い。','',
        '| 相手 | 値・LDなし | 値・LDあり | 値＋微分・LDなし | 値＋微分・LDあり |','|---|---:|---:|---:|---:|'])
        for lib in LIBS[:-1]:
            cells=[]
            for mode in ['value','gradient']:
                for profile in PROFILES:
                    key=lib+'/'+profile+'/'+mode
                    cells.append('—' if lib=='vbm' and mode=='gradient' else fmt(s['ratio_vs_lcbinint'][selection][key]))
            rows.append('| '+LABEL[lib]+' | '+' | '.join(cells)+' |')
    cross_table('common_finite_valid_candidates')
    rows+=['','## 微分の追加費用とLDの費用','',
    '同じroundの時間同士を割って7回の中央値を取り、さらに幾何間の中央値とIQRを取った。共通有限候補集合を使用。各表の1超は速度向上ではなく追加時間の倍率。','',
    '| Library | 微分/値・LDなし | 微分/値・LDあり | LD/なし・値 | LD/なし・値＋微分 |','|---|---:|---:|---:|---:|']
    selection='common_finite_valid_candidates'
    for lib in LIBS:
        a=['—','—'] if lib=='vbm' else [fmt(s['gradient_overhead'][selection][lib+'/'+profile]) for profile in PROFILES]
        a+=[fmt(s['ld_cost'][selection][lib+'/value']), '—' if lib=='vbm' else fmt(s['ld_cost'][selection][lib+'/gradient'])]
        rows.append('| '+LABEL[lib]+' | '+' | '.join(a)+' |')
    rows+=['','## 全12幾何を残した感度確認','',
    'NaNや無効フラグが出た幾何もタイミングを隠さず含める。この表はAPI実行時間の記述統計であり、計算結果が科学的に使えることを意味しない。共通集合からの除外が結論を変えたか、この表で確認できる。','']
    cross_table('all_executions')
    rows+=['','## 入力タイプ別のLD追加費用','',
    '以下は入力に基づく記述的な小分類で、solver routeの認証や独立な母集団の層化ではない。共通有限候補集合を使用し、各群の各ケースを等重みで扱う。全12ケース・全群の統計はsummary.jsonにも保存した。','',
    '| Group | Library | LD/なし・値 | LD/なし・値＋微分 |','|---|---|---:|---:|']
    for group,entries in s['grouped_statistics'].items():
        entry=entries['common_finite_valid_candidates']
        for lib in LIBS:
            cells=[fmt(entry['ld_cost'].get(lib+'/value',{'n':0})),'—' if lib=='vbm' else fmt(entry['ld_cost'].get(lib+'/gradient',{'n':0}))]
            rows.append('| '+group+' (n='+str(len(entry['geometry_ids']))+') | '+LABEL[lib]+' | '+' | '.join(cells)+' |')
    rows+=['','case名のuniform等は元データの識別子を保持したもの。今回のLD条件はprofile列で判断する。`case_ratios.tsv`には各ケースの時間中央値と倍率を保存した。','']
    rows+=['','## ケース別倍率（相手 / lcbinint）','',
    '| Geometry | LD | mode | VBM | MicroLUX | MicroJAX | autodiff-vbm |','|---|---|---|---:|---:|---:|---:|']
    for c in cohort['cases']:
        name=c['id']
        for profile in PROFILES:
            for mode in ['value','gradient']:
                cells=[]
                for lib in LIBS[:-1]:
                    r=s['per_geometry'][name]['ratios_vs_lcbinint'].get(lib+'/'+profile+'/'+mode)
                    cells.append('—' if r is None else f'{r:.3f}×')
                rows.append('| '+name+' | '+profile+' | '+mode+' | '+' | '.join(cells)+' |')
    rows+=['','## 数値診断','',
    'quality in summary.json retains finite counts across all 7 repeats, last-output finite counts, lcbinint status/convergence/gradient-valid counts, numerical repeat variation, and value/gradient-mode differences. All numerical candidates and timing samples are in each shard/raw.npz. Cross-library deviations are also recorded: VBM and autodiff-vbm count as one family in the value consensus; gradient rows with a nonfinite value or an invalid lcbinint flag are excluded from the gradient consensus. These medians are descriptive, not truth references. Finite outputs and gradient_valid do not certify independent accuracy; support_unproven is retained. The common finite subset must not be described as accuracy-matched.','',
    '| Geometry | LD | Library | 値の有限数 | 微分モード値の有限数 | 微分有限成分 | LC status counts | LC valid components |','|---|---|---|---:|---:|---:|---|---|']
    for c in cohort['cases']:
        name=c['id'];n=len(c['times'])
        for profile in PROFILES:
            for lib,q in s['quality'][name].items():
                v=q[profile+'/value'];g=q.get(profile+'/gradient')
                rows.append('| '+name+' | '+profile+' | '+LABEL[lib]+f" | {v['finite_values_last']}/{n} | "+('— | —' if g is None else f"{g['finite_values_last']}/{n} | {g['finite_gradient_components_last']}/{7*n}")+f" | {v.get('status_counts','—')} | "+('—' if g is None else str(g.get('gradient_valid_components','—')))+' |')
    rows+=['','## 来歴と再開','',
    'inputs.jsonに元データのhashと採用した幾何・時刻列を固定。manifest.json、worker.py、coordinator.py、loaded_modules、external-provenance.jsonにCPU/build/source/native identitiesを記録。元の未コミット整理差分と先行比較は保全している。外部libraryやsolver toleranceは変更していない。MicroLUXの既存nativeはhashを固定しており、source HEADからbuild provenanceを推測しない。','',
    'Reproduce/resume with the existing myenv Python: `python coordinator.py`. All completed geometry/library shards are reused only under the same manifest. `python analyze.py` regenerates statistics and figures without solver calls. Existing failed jobs/logs must be preserved before retry.','',
    'The cohort is selected for coverage, not iid sampling; no universal speed claim follows. First-call/JIT cost is outside the primary steady-state ratios and remains separately available. Warnings/capacity messages remain in jobs/*/worker.log.']
    (HERE/'REPORT.md').write_text('\n'.join(rows)+'\n')

def plot(s):
    os.environ.setdefault('MPLCONFIGDIR',str(HERE/'scratch/mpl'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    selection='common_finite_valid_candidates'
    def draw(ax,keys,stats,label,offset):
        groups=[stats[k] for k in keys]
        med=np.array([g['median'] if g['n'] else np.nan for g in groups]);lo=np.array([g['q25'] if g['n'] else np.nan for g in groups]);hi=np.array([g['q75'] if g['n'] else np.nan for g in groups])
        ax.errorbar(np.arange(len(keys))+offset,med,yerr=np.vstack([med-lo,hi-med]),fmt='o',label=label)
    fig,axes=plt.subplots(1,2,figsize=(11,4.8))
    for ax,mode in zip(axes,['value','gradient']):
        libs=LIBS[:-1] if mode=='value' else [lib for lib in LIBS[:-1] if lib!='vbm']
        for profile,offset,label in [('uniform',-.08,'Uniform'),('linear_ld05',.08,'Linear LD, u=0.5')]:
            draw(ax,[lib+'/'+profile+'/'+mode for lib in libs],s['ratio_vs_lcbinint'][selection],label,offset)
        ax.axhline(1,color='0.5',linestyle='--');ax.set_yscale('log');ax.set_ylabel('t_other / t_lcbinint\nAcross-case median and IQR');ax.set_xlabel(('Value only' if mode=='value' else 'Value + seven derivatives')+f" (n={len(s['common_finite_valid_geometry_ids'])})");ax.set_xticks(range(len(libs)),[LABEL[x] for x in libs],rotation=20)
    axes[0].legend();fig.tight_layout();fig.savefig(HERE/'speed_ratios.png',dpi=160);fig.savefig(HERE/'speed_ratios.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.8))
    libs=[x for x in LIBS if x!='vbm'];ax=axes[0]
    for profile,offset,label in [('uniform',-.08,'Uniform'),('linear_ld05',.08,'Linear LD, u=0.5')]:draw(ax,[lib+'/'+profile for lib in libs],s['gradient_overhead'][selection],label,offset)
    ax.set_xticks(range(len(libs)),[LABEL[x] for x in libs],rotation=20);ax.set_ylabel('t_value+gradient / t_value\nAcross-case median and IQR');ax.legend()
    ax=axes[1]
    for mode,offset,label in [('value',-.08,'Value only'),('gradient',.08,'Value + seven derivatives')]:
        stats=s['ld_cost'][selection];keys=[lib+'/'+mode for lib in LIBS];stats={**stats,**{key:{'n':0,'median':None,'q25':None,'q75':None} for key in keys if key not in stats}};draw(ax,keys,stats,label,offset)
    ax.set_xticks(range(len(LIBS)),[LABEL[x] for x in LIBS],rotation=20);ax.set_ylabel('t_LD / t_uniform\nAcross-case median and IQR');ax.legend()
    for ax in axes:ax.set_xlabel(f"Library (n={len(s['common_finite_valid_geometry_ids'])})");ax.set_yscale('log');ax.axhline(1,color='0.5',linestyle='--')
    fig.tight_layout();fig.savefig(HERE/'paired_cost_ratios.png',dpi=160);fig.savefig(HERE/'paired_cost_ratios.pdf');plt.close(fig)
if __name__=='__main__':main()
