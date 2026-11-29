LOMを外した今回のモデルは、s(t)=s(t0)の一定値。視差、t0,tE,u0,rho,q,alpha,piEN,piEEは元のモデルと同一で、再フィットしていない。前のLOMあり比較とは物理モデルも変わっているため、前後の時間比をそのままAPI呼び出し overhead の改善倍率とは呼ばない。

今回の全5実装比較は、視差軌跡計算を含む系列全体の呼び出し。native VBMはBinaryLightCurveParallaxを直接使い、ADは同名public API。LC/MicroJAX/MicroLUXはpublic APIの合成で同じ軌跡を計算するが、ADの増光率出力はHLOから除去される。個々の時刻に分割して外側から呼ぶ処理はない。
