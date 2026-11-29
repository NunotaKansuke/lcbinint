#!/bin/bash
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$PWD/evidence/public_api_stage_profile_20261020"
py=/home/nunota/.miniconda3/envs/myenv/bin/python
export PROFILE_TAG=detailed
 taskset -c 0 "$py" evidence/public_api_stage_profile_20261020/run-detailed.py profile > evidence/public_api_stage_profile_20261020/detailed.log 2>&1
export PROFILE_TAG=cold ROOT_POLICY=1 ONLY_LOM=1
 taskset -c 0 "$py" evidence/public_api_stage_profile_20261020/run-detailed.py profile > evidence/public_api_stage_profile_20261020/cold.log 2>&1
unset ROOT_POLICY ONLY_LOM
export PROFILE_TAG=baseline
 taskset -c 0 "$py" evidence/public_api_stage_profile_20261020/run-detailed.py baseline > evidence/public_api_stage_profile_20261020/baseline.log 2>&1
