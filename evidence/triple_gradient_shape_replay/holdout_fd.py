exec(open('evidence/triple_gradient_shape_replay/holdout.py').read().split('for index,r in enumerate(source):')[0])
refs=json.loads((P/'holdout.json').read_text())['rows']
for i in [8,10,32,40,42]:
 r=refs[i];c=r['case'];p=[*c['source'],c['rho'],*c['masses'][1:],c['lenses'][1][0],*c['lenses'][2]];h=l.create()
 for j in range(8):
  row=dict(index=i,parameter=j,strict=r['strict']['output'][12+j],replay=r['after']['output'][12+j],steps=[]);rows.append(row)
  for step in [3e-5,1e-5]:
   pair=[]
   for sign in [1,-1]:
    q=p.copy();q[j]+=sign*step;o=(C.c_double*24)();l.evaluate(h,(C.c_double*8)(*q),r['limb'],1e-9,0,o);pair.append(list(o))
   fd=(pair[0][0]-pair[1][0])/(2*step);row['steps'].append(dict(h=step,fd=fd,pair=pair))
  print(i,j,'strict',row['strict'],'old replay',row['replay'],'FD',[s['fd']for s in row['steps']],flush=True)
  (P/sys.argv[2]).write_text(json.dumps(dict(rows=rows),indent=2))
 l.destroy(h)
