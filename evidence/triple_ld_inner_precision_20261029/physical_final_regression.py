import sys
from pathlib import Path
D=Path(__file__).resolve().parent
sys.meta_path=[f for f in sys.meta_path if '_lcbinint_editable' not in str(f)]
sys.path.insert(0,str(D/'physical-final-package'))
import lcbinint,pytest
print(lcbinint._native.__file__,flush=True)
raise SystemExit(pytest.main(['-q']+['tests/regression/'+f for f in ['test_triple_ld_radial_resolution.py','test_triple_pole_partition.py','test_triple_caustic_progress.py','test_point_source_safety.py','test_triple_event_precision.py','test_triple_ld_contact_gradients.py','test_triple_local_images.py','test_triple_repaired_contact_packets.py','test_triple_contact_resolution.py','test_triple_faint_images.py','test_triple_expanded_contract.py','test_triple_endpoint_promotion.py','test_triple_default_pipeline.py','test_triple_cusp_component.py']]))
