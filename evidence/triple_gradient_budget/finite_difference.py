import sys,pathlib,json,os,ctypes as C
P=pathlib.Path(__file__).resolve().parent;R=P.parent.parent
sys.meta_path=[f for f in sys.meta_path if '_lcbinint_editable' not in str(f)];sys.path.insert(0,str(R/'build-triple-native'));import lcbinint as n
os.sched_setaffinity(0,{0});report={'rows':[],'reference':'Native value integral with current full support, quad-refined event centres, atol=1e-10, rtol=1e-9, max_refinements=512. No derivative expressions used in reference flux.'}
lib=C.CDLL(str(P/'stages.so'));lib.create.argtypes=[C.POINTER(C.c_double)];lib.create.restype=C.c_void_p;lib.destroy.argtypes=[C.c_void_p];lib.reference.argtypes=[C.c_void_p]+[C.c_double]*4+[C.POINTER(C.c_double)]
for name in ['regular','contact','large','far','large_nearby']:
 for limb in ([.5] if name=='large_nearby' else [0.,.5]):
  case=json.load(open(R/'evidence/triple_resultant_degree_reduction/conditions'/f'{"large" if name=="large_nearby" else name}-algebraic-r0.001-u{limb}-route{int(limb!=0)}.json'))['case'];lenses=[complex(*z) for z in case['lenses']];source=complex(*case['source']);rho=case['rho']
  if name=='large_nearby':
   case['source']=[.1258549239677236,.06379371886791989];source=complex(*case['source'])
  geom=(C.c_double*9)(*[a for z,m in zip(case['lenses'],case['masses']) for a in (*z,m)]);state=lib.create(geom)
  g=n.triple_algebraic(lenses,case['masses'],source,rho,limb=limb,with_gradient=True,atol=1e-8,rtol=1e-6)
  assert g['value_converged'] and g['gradient_reliable'],(name,g)
  for j,key in enumerate(['source_x','source_y','rho','m1','m2','a','bx','by']):
   for factor in [3e-4,1e-4]:
    h=factor*rho if j<3 else factor*.1;vals=[]
    for sign in [1,-1]:
     s=source+sign*h*(1 if j==0 else 1j) if j<2 else source
     r=rho+sign*h if j==2 else rho
     reference_state=state
     if j>=3:
      ls=list(lenses);ms=list(case['masses'])
      if j in (3,4):ms[j-2]+=sign*h;ms[0]-=sign*h
      elif j==5:ls[1]+=sign*h
      elif j==6:ls[2]+=sign*h
      else:ls[2]+=sign*h*1j
      gg=(C.c_double*9)(*[a for z,m in zip(ls,ms) for a in (z.real,z.imag,m)])
      reference_state=lib.create(gg)
     out=(C.c_double*3)();lib.reference(reference_state,s.real,s.imag,r,limb,out)
     if j>=3:lib.destroy(reference_state)
     assert out[2],(name,list(out))
     vals.append(out[0])
    fd=(vals[0]-vals[1])/(2*h);analytic=g['canonical_gradient'][j]
    row=dict(case=name,limb=limb,parameter=key,h=h,analytic=analytic,fd=fd,difference=abs(fd-analytic));report['rows'].append(row);P.joinpath('finite-difference.json').write_text(json.dumps(report,indent=2))
    assert abs(fd-analytic)<=1e-4+2e-4*abs(fd),row
  lib.destroy(state)
  print(name,limb,'PASS',flush=True)
report['status']='PASS';P.joinpath('finite-difference.json').write_text(json.dumps(report,indent=2))
