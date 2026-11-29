import sys
from pathlib import Path
sys.meta_path=[f for f in sys.meta_path if "_lcbinint_editable" not in str(f)]
sys.path.insert(0,str(Path(__file__).resolve().parent/"candidate-package"))
import lcbinint,pytest
raise SystemExit(pytest.main(["tests/regression/test_triple_repaired_contact_packets.py","-q"]))
