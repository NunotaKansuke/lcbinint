"""Freeze the selected polar geometry implementation and measured acceptance."""
import hashlib,json,shutil
from pathlib import Path
from polar_local_adaptive_check import ROOT,load_native
OUT=ROOT/'tests/diagnostics/results/recal2026/polar-geometry-rework'
RUN=ROOT/'tests/diagnostics/results/recal2026/polar-speed-20261014/fold-footprint-final-full'
QUAD=ROOT/'tests/diagnostics/results/recal2026/polar-quadrature-rework'
def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    summary=read(RUN/'summary.json');manifest=read(RUN/'manifest.json')
    matrix=read(ROOT/'tests/diagnostics/results/recal2026/polar-speed-20261014/fold-footprint-final-validation/independent-validation.json')
    regression=read(QUAD/'fold-footprint-final-regression/validation.json')
    holdout=read(QUAD/'fold-footprint-final-holdout/validation.json')
    mesh=read(OUT/'mesh-validation.json');api=read(OUT/'fold-footprint-api/api-check.json')
    root=read(OUT/'root-audit.json');fold=read(OUT/'fold-model-audit.json');fixed=read(OUT/'fixed-regression.json')
    green=read(OUT/'independent-uniform-green.json')
    refinements=read(OUT/'holdout-reference-refinements.json')
    native=Path(load_native().__file__)
    checks={path:sha(ROOT/path)==value for path,value in manifest['source_files'].items()}
    checks['matrix_native']=matrix['native_sha256']==sha(native)
    checks['holdout_native']=holdout['native_sha256']==sha(native)
    checks['mesh_native']=mesh['native_sha256']==sha(native)
    checks['runner']=manifest['candidate_sha256']==sha(RUN/'runner')
    if not all(checks.values()):raise RuntimeError('source or native identity changed')
    if summary['conditions']!=14432 or summary['new_reference_disagreements']:raise RuntimeError('full accuracy regression')
    if any(g['candidate_rejected'] for g in summary['groups']):raise RuntimeError('full candidate contains unaccepted requests')
    for r in [matrix['summary'],regression['summary'],mesh['summary']]:
        if r['false_accepts'] or r['contract_failures'] or r['exceptions']:raise RuntimeError('validation failed')
    if api['failures'] or root['failures'] or fold['failures'] or fixed['magnification_bit_mismatches']:raise RuntimeError('regression failed')
    corrected={r['id']:r['values'][-1]['value'] for r in green if r['valid']}
    annotated=[]
    for row in holdout['rows']:
        r=dict(row)
        if row['id'] in corrected:
            r['updated_reference_method']='mp50_point_images_and_contact_split_Green_integral'
            r['updated_relative_error']=abs(row['result']['magnification']/corrected[row['id']]-1)
            r['updated_false_accept']=row['result']['estimated_target_met'] and r['updated_relative_error']>row['target']
        else:r['updated_false_accept']=r['false_accept']
        annotated.append(r)
    holdout_summary=dict(original=holdout['summary'],updated_false_accepts=sum(r['updated_false_accept'] for r in annotated),
        updated_reference_ids=list(corrected),uncertain_reference_conditions=holdout['summary']['uncertain_reference_conditions'])
    if holdout_summary['updated_false_accepts']:raise RuntimeError('new holdout failed after independent reference checks')
    (OUT/'annotated-new-holdout.json').write_text(json.dumps(dict(summary=holdout_summary,rows=annotated,green=green),indent=2)+'\n')
    frozen=OUT/'selected-source'
    for rel in manifest['source_files']:
        dest=frozen/rel;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/rel,dest)
    shutil.copyfile(native,frozen/native.name)
    acceptance=dict(state='implemented_and_validated_with_remaining_reference_limits',
        scientific_acceptance='conditional_empirical_validation',CALIBRATED=False,certified=False,complete_error_model=False,
        full=summary,matrix=matrix['summary'],regression=regression['summary'],new_holdout=holdout_summary,
        mesh=mesh['summary'],api_checks=len(api['checks']),api_failures=api['failures'],root=root,fold_conditions=fold['conditions'],
        fixed_conditions=fixed['conditions'],source_identity_checks=checks,
        baseline=str((ROOT/'tests/diagnostics/results/recal2026/polar-speed-20261014/selected-hybrid-full/runner').relative_to(ROOT)),
        source_files=manifest['source_files'],native_sha256=sha(native),compiler_command=manifest['compiler_command'])
    (OUT/'acceptance.json').write_text(json.dumps(acceptance,indent=2)+'\n')
    lines=['# Polarの境界モデル・根の追跡・探索情報の保持','',
        '## 結果','',
        '単一のradial birth/deathに対する解析的fold補正と残差積分、確認付きの根の追跡、初期探索の最大・最小面積とrun数の保持を実装した。全14,432条件で新しい保存参照との不一致0、未受理0。保存参照との既存不一致3件は除外していない。Cartesianと同様、数値的受理と科学的な全面保証を分ける。`CALIBRATED=false`, `certified=false`, `complete_error_model=false`。','',
        '## 速度比較','',
        '基準は前回採用済みのradial-hybrid版。CPU0・1 thread、同じ入力・要求精度、warmup 1回＋測定3回の中央値、32入力ごとに実行順を交互にした。中心像・初期caustic構築は計時外、探索・根の処理・誤差推定・適応積分は計時内。初期角度比の変更は今回のアルゴリズム変更に含む。VBMの保存時間との比較は新しい同条件測定ではない。','',
        '| Profile | 要求精度 | 条件数 | 基準時間 / 今回時間 中央値 | 今回 ms 中央値 | 保存参照との不一致 | 未受理 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for g in summary['groups']:
        lines.append(f"| {g['profile']} | {g['target']:.0e} | {g['conditions']} | {g['median_baseline_over_candidate']:.3f} | {g['median_candidate_ms']:.4f} | {g['candidate_reference_disagreements']} | {g['candidate_rejected']} |")
    lines += ['', '## 実装','',
        '- 発見は半径4 bins・polar比4。角度積分は比256から始め、角度深さ18、半径深さ10、最大1,000,000 map。角度と半径を別々に適応させる。初期角度を粗くした分、旧比64・深さ16と同じ最小角度幅まで到達する。',
        '- 隣の角度のstationary根を分割候補に使い、Bernstein係数の符号変化で全radial domainの根数を確認する。曖昧な係数・複数根・64反復で未収束なら既存の完全探索へ戻す。512 epsのroundoff guardは厳密な区間演算による証明ではない。',
        '- 実limb根は前の列の境界位置とdr/dphiで予測し、元の物理的inside/outside bracket内で解く。Newton stepだけで受理せず、内外点で位置誤差を確認する。Uniformのr dr積分は厳密primitive、LDは元のradial適応と誤差予算を保持。',
        '- P=0, P_r=0に対応する角度contactを、LD積分を繰り返さずにgeometryだけで探索。単一の出現消滅・正のradial曲率に限って補正し、hole形成・複数contact・未解決seedでは元の角度制御を使う。',
        '- F=-A u+B(r-r_tip)^2/2に対し、Uniform成分は(1-c) 2 r_tip sqrt(2 A/B) sqrt(u)、linear-LD成分はc pi r_tip A u/(rho sqrt(2 B))。この既知の端点成分を引いた残差に既存の64倍defect・変動幅のguardを適用し、モデル成分の積分を解析的に戻す。全体の安全係数は下げていない。',
        '- 初期探索のrun断片をradial方向で併合し、各角度groupの最大・最小面積、run数の最大・最小の代表列を保持する。膨らみとくびれ・holeの両方を実列で確認する。実run数が積分点に現れない場合は強い細分化guardを残す。coarseのrun数そのものを完全性証明には使わない。',
        '- fold補正の子区間は一つの物理的角度tileとして管理。新しいrunが現れた、収束が停滞、32子区間、深さ上限ではtile全体を元の積分に戻す。部分区間を全体に置き換える二重加算を防ぐ。',
        '- Binaryの反射対称性を探索前・公開APIのpoint seed計算前に揃える。unsupported LD、表現不能なsource flux、integer capacityを超えたdiscovery lattice、C++ requestの不正な深さ・予算・toleranceを拒否する。',
        '- 通常light-curve routingと固定polarは変更なし。固定32/64の424出力はbit一致。commit・push・mergeは未実施。','',
        '## 検証','',
        f"- 既存独立参照: {matrix['summary']['conditions']}条件・全受理、参照を確定できた795条件で精度違反0。参照未確定3条件を保持。",
        f"- 既知のcontact失敗例を含む再検証: {regression['summary']['conditions']}条件・全受理・精度違反0。これは改善に使った入力の回帰検証であり、新規holdoutではない。",
        f"- 調整に使っていないseed202610140508のholdout: 288条件・全受理。整数上限の保護を追加した最終sourceでも同じ入力を再評価。原参照では2件の不一致。下記の独立高精度参照により更新した後は精度違反0。参照未確定6条件は成功数に含めない。",
        f"- 初期mesh・反射: {mesh['summary']['conditions']}条件、bins2/4/8・角度比32/64/256・要求1e-3/1e-4。全受理・精度違反0、216反射対で差0。",
        f"- API/physics: {len(api['checks'])}項目、失敗0。根の検査42,000件、失敗0。quadratic foldモデルの独立radial積分96条件、最大相対差{fold['maximum_relative_error']:.3g}。",
        '- 無条件の角度変数変換は新規holdoutで1件の過小推定を発生。元の角度値との一致を直接要求すると、全条件で約25%遅くなった。両案のraw data・sourceを残し、採用しなかった。','',
        '## 参照値の問題と残る範囲','',
        '- fresh-18 Uniformの旧VBM参照8545.8686764に対し、50桁point-image解とsource-boundary Green積分は8547.1198801。quinticのdeflationで全候補を確認し、source-boundaryのcontactを高精度で解いて区間を分けた。coarse/fine差5.1e-9相対、fine積分indicator3.1e-6絶対、警告0。polarを支持し、この2条件の原参照の不一致を別ファイルで更新した。原データは削除していない。',
        '- 既存1361 Uniformも高精度Green値12363.4021670がpolarを支持する。旧保存参照12366.7498027、通常の新規VBM Uniform12358.1072と異なる。fineの積分indicator5.2e-7絶対・警告0、coarse/fine差6.95e-8相対。',
        '- 別holdoutのfresh-30 LD2条件は、独立Uniform-area layer-cakeでnativeと一致し、元のDark参照の偏りを確認した。fresh-6 LDの厳しい1e-5照合は30秒の独立参照予算内に収束せず未解決。',
        '- 保存1366/3486のLD参照の最終照合は未解決。異なるLD積分はpolarに近い値を出すが、厳しい精度で安定した独立参照を作れていない。成功扱いにはしない。',
        '- smooth角度区間の4次defectと補正後6次値の次数の違いは残る。今回の高速化は端点モデル・根の追跡・探索の再利用によるもので、全面的な誤差上界の完成ではない。接触退化・小さいqの全域・非linear LD・triple lensは保証範囲に追加していない。','',
        '## 再現・保存','',
        '- `selected-source/`: manifestで一致を確認した実装・binding・request・runner source・native extension。',
        '- `../polar-speed-20261014/fold-footprint-final-full/`: baseline/candidate raw TSV・joined・manifest・source snapshots・status・error audit。',
        '- `../polar-quadrature-rework/fold-footprint-new-holdout/validation.json`: 最後の未更新raw holdout。',
        '- `annotated-new-holdout.json`, `independent-uniform-green.json`, `holdout-reference-refinements.json`: 原参照と独立参照の照合。',
        '- `acceptance.json`: 検証結果とソースidentity。',
        '- Interpreterは既存myenv、buildは`build-adaptive-production`。全task artifactsはrepo内。長時間jobは完了までこのturn内で監視し、detachしたとは扱っていない。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    handoff=ROOT/'tests/diagnostics/recal2026/HANDOFF_polar_geometry_and_continuation_20261014.md'
    handoff.write_text('# Polar geometry・continuation 引き継ぎ\n\n'
        'ブランチfeature/boundary-error-and-discriminant-support、基点285ce8e4。既存dirty workを保持した未コミット作業。\n\n'
        '[最新report](../results/recal2026/polar-geometry-rework/REPORT.md)とacceptance.jsonを参照。\n\n'
        '採用は単一radial birth/deathの解析的foldモデルと残差積分、確認付きstationary/limb根の追跡、最大・最小面積とrun数の探索情報保持。角度変数変換の全体適用は精度または速度の理由で不採用。\n\n'
        'Defaultの通常routeは変更なし。explicit adaptive polarはradial bins4、angular ratio256、angular depth18、radial depth10、map budget1M。\n\n'
        '全14,432条件で新しい保存参照との不一致0、未受理0。既存不一致3は保持。50桁Green参照が1361と新規fresh-18 Uniformのnative値を支持。LD1366/3486と別holdout fresh-6の厳しい参照確認は未解決。CALIBRATED=false / certified=false / complete_error_model=false。\n\n'
        '再現はreportの保存先とcompiler commandを使う。追加の改善は現在のsourceを凍結したbaselineに対して測定し、元の参照データ・失敗例・不採用の実装を上書きしない。\n')
    print(json.dumps(dict(identity_checks=len(checks),new_disagreements=len(summary['new_reference_disagreements']),
        new_holdout_updated_false_accepts=holdout_summary['updated_false_accepts'],report=str(OUT/'REPORT.md')),indent=2))
if __name__=='__main__':main()
