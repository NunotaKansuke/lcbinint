exec(open('evidence/triple_gradient_shape_replay/holdout.py').read().split('for index,r in enumerate(source):')[0])
l.replay_tuned.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.c_int,C.POINTER(C.c_double)]
refs=json.loads((P/'holdout.json').read_text())['rows']
for i in [4,8,10,12,28,32,40,42]:
 r=refs[i];c=r['case'];p=(C.c_double*8)(*c['source'],c['rho'],*c['masses'][1:],c['lenses'][1][0],*c['lenses'][2]);h=l.create()
 for radial in [5,6,7,8]:
  for angular in ([4,6]if r['limb']else[4]):
   o=(C.c_double*24)();l.replay_tuned(h,p,r['limb'],r['rtol'],radial,angular,o)
   ratio=max(abs(a-b)/(1e-4+2e-4*abs(b))for a,b in zip(o[12:20],r['strict']['output'][12:20]))
   row=dict(index=i,radial=radial,angular=angular,ratio=ratio,output=list(o));rows.append(row);print(i,radial,angular,ratio,list(o[6:9]),flush=True)
   (P/sys.argv[2]).write_text(json.dumps(dict(rows=rows),indent=2))
 l.destroy(h)
