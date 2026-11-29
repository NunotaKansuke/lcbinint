from pathlib import Path
import json,numpy as np
O=Path(__file__).resolve().parent
raw=np.loadtxt(O/'native_geometry_stages.txt').reshape(3,2,401,30)
names=['jacobian_adapter','binary_selector_inclusive','caustic_seeds','source_disk_evaluate','refined_caustic_cover','fused_total','value_frontier_or_extra_geometry_integral','hex_tangent','fused_frontier_inclusive','close_pair_geometry_detection','regular_chart_retry','gaussian_replay_inclusive']
summary={}
for grad in range(2):
 data=raw[1:,grad]
 reference=np.load(O/('gradient.npz' if grad else 'value.npz'))
 for repeat in range(2):
  np.testing.assert_array_equal(data[repeat,:,4],reference['magnifications'])
  np.testing.assert_array_equal(data[repeat,:,5],reference['nodes'])
 summary[str(grad)]=dict(stages_ms=dict(zip(names,map(float,np.median(data[:,:,6::2].sum(axis=1),axis=0)))),calls=dict(zip(names,map(int,np.median(data[:,:,7::2].sum(axis=1),axis=0)))))
(O/'native_geometry_stages.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
