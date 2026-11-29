from pathlib import Path
import numpy as np,json,struct,hashlib
E=Path('evidence/epoch_reuse_20261020');P=Path('evidence/public_api_stage_profile_20261020/detailed-outputs.npz');z=np.load(P);info=json.loads(Path('evidence/kb230598_api_comparison_20261018/inputs.json').read_text());q=info['params']['q'];prefix='kepler__uniform__geometry__0__';a=np.column_stack([z[prefix+k] for k in ['separation','source_x','source_y']]).astype('<f8')
(E/'geometry.bin').write_bytes(struct.pack('<Qd',len(a),q)+a.tobytes());(E/'geometry-input.json').write_text(json.dumps({'source':str(P),'sha256':hashlib.sha256(P.read_bytes()).hexdigest(),'n':len(a),'q':q},indent=2))
