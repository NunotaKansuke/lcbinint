exec(open('evidence/triple_gradient_shape_replay/holdout.py').read().split('for index,r in enumerate(source):')[0])
l.replay_tuned.argtypes=[C.c_void_p,C.POINTER(C.c_double),C.c_double,C.c_double,C.c_int,C.c_int,C.POINTER(C.c_double)]
refs=json.loads((P/'holdout-local-repair.json').read_text())['rows']
for r in refs:
 i=r['index'];c=r['case'];p=(C.c_double*8)(*c['source'],c['rho'],*c['masses'][1:],c['lenses'][1][0],*c['lenses'][2]);h=l.create()
 for radial in [4,5]:
  o=(C.c_double*24)();l.replay_tuned(h,p,r['limb'],r['rtol'],radial,4,o)
  ratio=max(abs(a-b)/(1e-4+2e-4*abs(b))for a,b in zip(o[12:20],r['strict']['output'][12:20]))
  row=dict(index=i,radial=radial,ratio=ratio,output=list(o));rows.append(row);print(i,radial,o[3],ratio,list(o[6:9]),flush=True)
  (P/sys.argv[2]).write_text(json.dumps(dict(rows=rows),indent=2))
 l.destroy(h)
