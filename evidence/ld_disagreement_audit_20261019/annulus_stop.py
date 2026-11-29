exec(compile(open(__file__.replace('annulus_stop.py','sweep.py')).read().split('rows=[]')[0],__file__,'exec'))
case='broad_source_uniform';params=json.loads((base/case/'lcbinint/result.json').read_text())['params'];v=b.parameter_vector(params);t=-.272;tau=t*np.exp(-v[5]);x=params['u0']*np.sin(params['alpha'])-tau*np.cos(params['alpha']);y=-params['u0']*np.cos(params['alpha'])-tau*np.sin(params['alpha']);rows=[]
for tol,rtol,n in [(1e-3,1e-3,1),(1e-7,1e-3,1),(1e-3,1e-7,1),(1e-7,1e-7,1),(1e-3,1e-3,2),(1e-3,1e-3,4),(1e-3,1e-3,8),(1e-3,1e-3,16)]:
 c=b.VBM();c.Tol=tol;c.RelTol=rtol;c.a1=.5;c.a2=0.;c.minannuli=n;val=c.BinaryLightCurve(v.tolist(),[t])[0][0];rows.append({'tol':tol,'rtol':rtol,'minannuli':n,'value':val})
 print(rows[-1],flush=True)
c=b.VBM();c.Tol=c.RelTol=1e-8;c.a1=0.;c.a2=0.;point=c.BinaryMag0(params['s'],params['q'],x,y);uniform=c.BinaryMag2(params['s'],params['q'],x,y,params['rho']);f0=1/(1-.5/3);fedge=(1-.5)/(1-.5/3);estimate=abs((uniform-point)*(f0-fedge)/4)
print('initial estimate',estimate,'threshold relative',.001*uniform,'point',point,'uniform',uniform)
(OUT/'annulus_stop.json').write_text(json.dumps({'rows':rows,'point':point,'uniform':uniform,'initial_error_estimate':estimate,'relative_threshold':.001*uniform},indent=2)+'\n')
