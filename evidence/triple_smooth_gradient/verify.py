import ctypes as C,json,pathlib,os
P=pathlib.Path(__file__).resolve().parent;R=P.parent.parent;os.sched_setaffinity(0,{0})
l=C.CDLL(str(P/'stages.so'));l.create.argtypes=[C.POINTER(C.c_double)];l.create.restype=C.c_void_p;l.destroy.argtypes=[C.c_void_p];l.stages.argtypes=[C.c_void_p,C.c_int]+[C.c_double]*5+[C.POINTER(C.c_double)];l.reference.argtypes=[C.c_void_p]+[C.c_double]*4+[C.POINTER(C.c_double)]
rows=[]
for old in json.load(open(R/'evidence/triple_gradient_curve_profile/gradient-parity.json'))['rows']:
 if not old['gradient']:continue
 c=json.load(open(R/'evidence/triple_resultant_degree_reduction/conditions'/f"{old['case']}-algebraic-r{old['rtol']}-u{old['limb']}-route{int(old['limb']!=0)}.json"))['case']
 geom=(C.c_double*9)(*[a for z,m in zip(c['lenses'],c['masses']) for a in (*z,m)]);state=l.create(geom);out=(C.c_double*30)();l.stages(state,1,*old['source'],c['rho'],old['limb'],old['rtol'],out);b=old['after']
 row=dict(case=old['case'],rtol=old['rtol'],limb=old['limb'],source=old['source'],out=list(out),baseline=b);rows.append(row);P.joinpath('parity.json').write_text(json.dumps(dict(rows=rows),indent=2))
 assert out[4] and out[5] and out[29],row
 assert abs(out[2]-b['mu'])<=out[3]+b['error_estimate']+1e-10,row
 for j in range(8):assert abs(out[12+j]-b['canonical_gradient'][j])<=out[21+j]+b['canonical_gradient_error_estimate'][j]+1e-8,(j,row)
 l.destroy(state)
P.joinpath('parity.json').write_text(json.dumps(dict(status='PASS',rows=rows),indent=2));print('PASS',len(rows),'baseline gradient comparisons')
