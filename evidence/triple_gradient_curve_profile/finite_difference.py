import sys,pathlib,json,os,ctypes as C
P=pathlib.Path(__file__).resolve().parent;R=P.parent.parent
sys.meta_path=[f for f in sys.meta_path if '_lcbinint_editable' not in str(f)];sys.path.insert(0,str(R/'build-triple-native'));import lcbinint as n
os.sched_setaffinity(0,{0});report={'rows':[],'reference':'Native value integral with current full support, quad-refined event centres, atol=1e-10, rtol=1e-9, max_refinements=512. No derivative expressions used in reference flux.'}
lib=C.CDLL(str(P/'stages.so'));lib.create.argtypes=[C.POINTER(C.c_double)];lib.create.restype=C.c_void_p;lib.destroy.argtypes=[C.c_void_p];lib.reference.argtypes=[C.c_void_p]+[C.c_double]*4+[C.POINTER(C.c_double)]
for name in ['regular','contact','large','far']:
 for limb in [0.,.5]:
  case=json.load(open(R/'evidence/triple_resultant_degree_reduction/conditions'/f'{name}-algebraic-r0.001-u{limb}-route{int(limb!=0)}.json'))['case'];lenses=[complex(*z) for z in case['lenses']];source=complex(*case['source']);rho=case['rho']
  geom=(C.c_double*9)(*[a for z,m in zip(case['lenses'],case['masses']) for a in (*z,m)]);state=lib.create(geom)
  g=n.triple_algebraic(lenses,case['masses'],source,rho,limb=limb,with_gradient=True,atol=1e-8,rtol=1e-6)
  assert g['value_converged'] and g['gradient_reliable'],(name,g)
  for j,key in enumerate(['source_x','source_y','rho']):
   for factor in [3e-4,1e-4]:
    h=factor*rho;vals=[]
    for sign in [1,-1]:
     s=source+sign*h*(1 if j==0 else 1j) if j<2 else source
     r=rho+sign*h if j==2 else rho
     out=(C.c_double*3)();lib.reference(state,s.real,s.imag,r,limb,out)
     assert out[2],(name,list(out))
     vals.append(out[0])
    fd=(vals[0]-vals[1])/(2*h);analytic=g['gradient'][j]
    row=dict(case=name,limb=limb,parameter=key,h=h,analytic=analytic,fd=fd,difference=abs(fd-analytic));report['rows'].append(row);P.joinpath('finite-difference.json').write_text(json.dumps(report,indent=2))
    assert abs(fd-analytic)<=1e-4+2e-4*abs(fd),row
  lib.destroy(state)
  print(name,limb,'PASS',flush=True)
report['status']='PASS';P.joinpath('finite-difference.json').write_text(json.dumps(report,indent=2))
