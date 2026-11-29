# 再実行

実行場所: `/rogue1_8/nunota/lcbinint/experiments/algebraic_boundary`

```sh
mkdir -p evidence/algebraic_lom_profile_20261019/tmp
TMPDIR="$PWD/evidence/algebraic_lom_profile_20261019/tmp" taskset -c 0 cmake --build build-point-selector -j 1
TMPDIR="$PWD/evidence/algebraic_lom_profile_20261019/tmp" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 0 /home/nunota/.miniconda3/envs/myenv/bin/python -B evidence/algebraic_lom_profile_20261019/finish.py
/home/nunota/.miniconda3/envs/myenv/bin/python -B evidence/algebraic_lom_profile_20261019/finalize.py
```

`finish.py` はctest、全時刻の値の差、通常API・全ヤコビアン・尤度と逆モードの速度、方向有限差分、全Pythonテストを順に実行する。スクリプトはビルド先を明示しており、インストール済みeditable finderを除いている。結果を同名ファイルへ上書きするため、既存結果を残すときは先にこのevidenceディレクトリを別名で保存する。
