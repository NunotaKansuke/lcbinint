from pathlib import Path
R=Path.cwd();E=R/'evidence/local_root_reuse_20261020';old=R/'evidence/radial_band_handoff_20261020'
s=(old/'worker.py').read_text().replace("evidence/radial_band_handoff_20261020","evidence/local_root_reuse_20261020").replace("evidence/radial_support_20261020/final-native","evidence/local_root_reuse_20261020/baseline-native")
(E/'worker.py').write_text(s)
s=(old/'compare.py').read_text().replace("evidence/radial_band_handoff_20261020","evidence/local_root_reuse_20261020")
(E/'compare.py').write_text(s)
s=(old/'routing.py').read_text().replace("evidence/radial_band_handoff_20261020","evidence/local_root_reuse_20261020")
(E/'routing.py').write_text(s)
