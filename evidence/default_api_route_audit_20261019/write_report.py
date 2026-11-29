from pathlib import Path
import json,hashlib,difflib,subprocess
h=Path(__file__).resolve().parent;root=h.parents[1];s=json.loads((h/'summary.json').read_text());run=json.loads((h/'optimized.json').read_text());native=Path(run['native_path']);assert hashlib.sha256(native.read_bytes()).hexdigest()==run['native_sha256']
rows=s['rows']; selected=[r for r in rows if r['profile']=='paper_ld' and r['dataset'] in ['MOA_R','KMTA02_I','KMTC02_V','KMTS42_I']]
table='\n'.join(f"| {r['dataset']} | {r['before_ms']:.3f} | {r['optimized_ms']:.3f} | {r['jit_ms']:.3f} | {r['speedup']:.3f} |" for r in selected)
report=f'''# 通常LightCurve APIの経路比較と軽量化

## 結果

このチェックアウトの通常の `curve(times, params)` 呼出しを変更した。詳細診断を要求しない場合は、同じnativeルーターから倍率と必須の状態フラグだけを直接出力する。時刻別計時、詳細診断の配列・文字列、全時刻の大型診断結果の保持を省く。JAXオプションやwarmupの指定は不要。

元のnative経路はすでに安全判定と倍率で根を再利用していた。先の二重根解法の修正はJAX FFIの値側にあった。今回はその修正済みFFIを使うJIT版の公開LightCurve APIと、通常のnative公開APIを比較した。

実観測18系列・77,843時刻、両LD条件で、通常APIの速度改善は系列別中央値でLDなし {s['by_profile']['uniform']['speedup']['median']:.3f}倍、LDあり {s['by_profile']['paper_ld']['speedup']['median']:.3f}倍。LDありの通常API時間/JIT時間の中央値は {s['by_profile']['paper_ld']['optimized_time_over_jit']['median']:.3f}。各LD条件とも18系列中12系列で通常APIが速かった。

| LDありの系列 | 変更前native ms | 変更後native ms | JIT ms | nativeの改善倍率 |
|---|---:|---:|---:|---:|
{table}

通常APIをJITへ一律に切り替える結果ではない。長いMOA_RではJITが約1.15倍速い。すべての入力でnativeが最速とは主張しない。最終通常APIでは既存の点源・近似・積分と解析的caustic安全判定、時刻内および時刻間の根の再利用を維持した。

## 比較条件

通常APIは現在、algebraic-boundaryを使う静的・単一光源のbinaryに限定される。したがって入口同士の比較では、実イベントの観測時刻と静的パラメータを使い、LOMと視差を両方外した。以前の「LOMなし・視差あり」比較とは別の物理モデルであり、両者の時間を直接混ぜない。再フィットや推論は実行していない。

両経路はcoordinates=vbm、同一の7物理パラメータ、同一の時刻配列、同一のLD係数、atol=rtol=1e-3、CPU affinity 0、1スレッド、float64。JIT版も `jax.jit(lambda times: curve(times, params))` という公開APIの呼出しを使った。系列全体を一括入力し、padding/chunkingはない。

各条件をコンパイル・ウォームアップ後に9回測定し、測定順を反転しながら中央値を求めた。JAXの同期を計時内に含めた。ファイルI/O、モデル構築、入力準備、JITコンパイルは計時外。18系列を等重みで集約しており、合計時間や全点重みの速度ではない。パラメータを固定した繰り返しであり、推論全体の速度を保証しない。

## 数値とテスト

実時刻18系列×両LD、および別の既存12ケース×両LDで、変更前後の通常APIの倍率はbitwise一致。status、value_converged、support_required、support_certified、seed_support_proven、frontier_discovery_completedも完全一致。通常呼出しと詳細診断付き呼出しの倍率も完全一致。JITとの倍率比較はrtol=atol=1e-9で通過した。JITのsupport表示は従来どおり集約された契約で、nativeの細分されたstatusと同一コードであるとは扱っていない。

既存12ケースの速度改善中央値はLDなし {s['synthetic']['speedup_by_profile']['uniform']['median']:.3f}倍、LDあり {s['synthetic']['speedup_by_profile']['linear_ld05']['median']:.3f}倍。積分が支配するケースの改善は小さい。今回は値や許容誤差を変更しない出力費用の削減であり、新たな独立精度認証ではない。

C++ unit_core 1/1成功、関連テスト37件成功、全regression/JAXテスト518 passed・3 skipped（284.17秒）。診断なしでも未認証積分の状態を維持し、微分候補とgradient_validも変わらないことを回帰テストで確認した。git diff --check成功。

## 採用しなかった候補

通常APIでも時刻間の根の引継ぎを外す候補を試した。MOA_Rでは約70 msまで短縮したが、系列別native/JIT時間比の中央値は約1.03–1.04となり、短い系列の通常経路を遅くした。この変更は採用せず、lens_model.cppは開始時の内容と完全一致に戻した。候補の測定はcold.json等に保存した。任意の観測数でルートを切り替える経験的な閾値は追加していない。

## 反映先と環境

反映先: {root}、branch experiment/algebraic_boundary。最終ビルド: build-point-selector。変更した通常APIはpython/lcbinint/__init__.py、python/lcbinint/algebraic_boundary.py、python/bind_lc.cpp。回帰テストとAccuracyControl.mdも更新した。既存作業は保全し、commit/pushはしていない。

共有myenvで指定なしにimportすると、親チェックアウト /rogue1_8/nunota/lcbinint/python/lcbinint と共有site-packagesのnativeを読む。この環境のeditable hookはPYTHONPATHだけよりも優先されるため、PYTHONPATH追加だけでは切り替わらなかった。共有環境や親チェックアウトは変更していない。

検証では対象のsource/nativeを明示してimportした。またdefault-import-smoke.logは、`python -S` とbuild-point-selector・既存site-packagesへの明示パスにより共有editable hookを避け、普通のimport lcbinintとLightCurve()のデフォルト呼出しを確認したもの。別のインストール済み環境へ修正版が自動反映したという意味ではない。

## 再現用ファイル

- benchmark.py: 実時刻18系列で通常API・詳細診断付き・JITを比較。
- before.json / optimized.json: 最終比較の時間、native hash、物理パラメータ。各-values.npz / -flags.npzに全出力。
- synthetic.py: 保存した12ケースで通常APIの変更前後を比較。synthetic-before / synthetic-optimizedが最終結果。
- analyze.py / summary.json: 倍率・フラグ一致のassertと中央値・四分位範囲。
- run_tests.py / tests.log / targeted-tests.log / ctest.log: 新ビルドに固定した検証。
- baseline-package/: 変更前のPythonパッケージとnativeを保全。
- after / cold / final: 中間候補の記録。最終採用版はoptimized。
- scoped.patch: 今回の作業だけの差分。以前の未コミット作業を含めない。
'''
(h/'REPORT.md').write_text(report)
pairs=[('init.before.py','python/lcbinint/__init__.py'),('algebraic_boundary.before.py','python/lcbinint/algebraic_boundary.py'),('bind_lc.before.cpp','python/bind_lc.cpp'),('AccuracyControl.before.md','docs/python/AccuracyControl.md')];chunks=[]
for old,new in pairs:chunks.extend(difflib.unified_diff((h/old).read_text().splitlines(True),(root/new).read_text().splitlines(True),fromfile='a/'+new,tofile='b/'+new))
p=root/'tests/regression/test_algebraic_boundary_unified.py';current=p.read_text();mark='\n\n@pytest.mark.parametrize("limb", [0., .5])\n@pytest.mark.parametrize("with_gradient", [False, True])\ndef test_default_call_preserves_reliability';assert current.count(mark)==1;old=current[:current.index(mark)]+'\n';chunks.extend(difflib.unified_diff(old.splitlines(True),current.splitlines(True),fromfile='a/tests/regression/test_algebraic_boundary_unified.py',tofile='b/tests/regression/test_algebraic_boundary_unified.py'));(h/'scoped.patch').write_text(''.join(chunks))
paths=[root/'python/bind_lc.cpp',root/'python/lcbinint/__init__.py',root/'python/lcbinint/algebraic_boundary.py',root/'tests/regression/test_algebraic_boundary_unified.py',native,h/'baseline-package/lcbinint'/native.name,root/'evidence/kb230598_no_lom_api_20261018/inputs.json',root/'evidence/kb230598_api_comparison_20261018/epochs.npz'];(h/'provenance.json').write_text(json.dumps({'head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),'native_sha256':run['native_sha256'],'sha256':{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},'test_result':'518 passed, 3 skipped','shared_environment_changed':False},indent=2)+'\n')
(h/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in sorted(h.iterdir()) if p.is_file() and p.name!='SHA256SUMS'))
print('report and scoped patch saved; final native hash verified')
