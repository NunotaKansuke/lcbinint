exec(open('evidence/triple_gradient_shape_replay/holdout.py').read().split('for index,r in enumerate(source):')[0])
l.reason.argtypes=[C.c_void_p];l.reason.restype=C.c_char_p
refs=json.loads((P/'holdout-local-repair.json').read_text())['rows']
for i,indices in [(8,[0,2,4,5]),(30,[0,2,4,5]),(40,[0,2,4,5]),(32,[0,2])]:
 r=refs[i];c=r['case'];p=[*c['source'],c['rho'],*c['masses'][1:],c['lenses'][1][0],*c['lenses'][2]];h=l.create()
 gradient=(C.c_double*24)();l.evaluate(h,(C.c_double*8)(*p),r['limb'],r['rtol'],2,gradient)
 for j in indices:
  row=dict(index=i,parameter=j,analytic=gradient[12+j],gradient_output=list(gradient),steps=[]);rows.append(row)
  for step in ([3e-7,1e-7]if i==32 else [3e-5,1e-5]):
   pair=[]
   for sign in [1,-1]:
    q=p.copy();q[j]+=sign*step;o=(C.c_double*24)();l.evaluate(h,(C.c_double*8)(*q),r['limb'],1e-8,0,o);pair.append(dict(output=list(o),reason=l.reason(h).decode()))
   fd=(pair[0]['output'][0]-pair[1]['output'][0])/(2*step);row['steps'].append(dict(h=step,fd=fd,pair=pair,error=abs(fd-row['analytic']),budget=1e-4+2e-4*abs(fd)))
  print(i,j,'analytic',row['analytic'],'FD',[s['fd']for s in row['steps']],'valid',[[a['output'][2]for a in s['pair']]for s in row['steps']],flush=True)
  (P/sys.argv[2]).write_text(json.dumps(dict(rows=rows),indent=2))
 l.destroy(h)
