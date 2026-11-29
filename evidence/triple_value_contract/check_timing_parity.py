import pathlib,json
P=pathlib.Path(__file__).resolve().parent;rows=json.load(open(P/'benchmark.json'))['rows'];n=0;worst=0.;maximum_error_delta=0.;exact_values=0
for row in rows:
 for before,after in zip(row['measurements']['before_value_mesh'],row['measurements']['value_mesh']):
  a,b=before['out'],after['out'];exact_values+=a[2]==b[2];maximum_error_delta=max(maximum_error_delta,abs(a[3]-b[3]));assert a[4:12]==b[4:12] and abs(a[2]-b[2])<=a[3]+b[3],(row['case'],row['rtol'],row['limb'],a,b)
  for j in range(8):
   difference=abs(a[12+j]-b[12+j]);worst=max(worst,difference);assert difference<=1e-11*(1+abs(a[12+j])),(row['case'],j,a,b)
  n+=1
(P/'timing-parity.json').write_text(json.dumps(dict(status='PASS',comparisons=n,scope='Exact convergence and work counts; values within combined errors. Timing engines have different preparation histories; see separate identical-history gradient-primal-parity.json',bitwise_equal_values=exact_values,maximum_error_delta=maximum_error_delta,maximum_gradient_difference=worst),indent=2))
print('PASS',n,'value-mesh primal/work-count comparisons; max gradient delta',worst)
