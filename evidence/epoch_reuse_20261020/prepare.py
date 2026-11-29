from pathlib import Path
import shutil,json,hashlib,subprocess
R=Path.cwd();E=R/'evidence/epoch_reuse_20261020';B=R/'evidence/public_api_stage_profile_20261020'
for d in ['src','include','python']:shutil.copytree(R/d,E/'before-source'/d,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
(E/'before-source/tests/unit').mkdir(parents=True,exist_ok=True);shutil.copyfile(R/'tests/unit/test_core.cpp',E/'before-source/tests/unit/test_core.cpp')
for d in ['lcbinint','lcbinint_jax']:shutil.copytree(R/'build-point-selector'/d,E/'baseline-native'/d,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
(E/'before.json').write_text(json.dumps({'head':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'master':subprocess.check_output(['git','rev-parse','master'],text=True).strip(),'source':{str(p.relative_to(R)):hashlib.sha256(p.read_bytes()).hexdigest() for p in list(R.glob('src/**/*.cpp'))+list(R.glob('src/**/*.hpp'))+list(R.glob('python/**/*.py'))}},indent=2))
s=(B/'setup-detailed.py').read_text().replace('evidence/public_api_stage_profile_20261020','evidence/epoch_reuse_20261020/current-profile');(E/'current-profile').mkdir(exist_ok=True);(E/'current-profile/setup.py').write_text(s)
s=(B/'run-detailed.py').read_text().replace('evidence/public_api_stage_profile_20261020','evidence/epoch_reuse_20261020/current-profile').replace('range(5):','range(3):');(E/'current-profile/run.py').write_text(s)
for n in ['worker.py','compare.py','routing.py']:
 s=(R/'evidence/local_root_reuse_20261020'/n).read_text().replace('evidence/local_root_reuse_20261020','evidence/epoch_reuse_20261020');(E/n).write_text(s)
