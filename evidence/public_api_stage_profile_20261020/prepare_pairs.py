from pathlib import Path
E=Path('evidence/public_api_stage_profile_20261020');s=(E/'run-detailed.py').read_text()
s=s.replace("rows=[];snap={};names=", "sys.path.insert(0,str(R/'evidence/orbital_cost_reduction_20261020'))\nfrom hardware_counters import HardwareCounters\ncounters=HardwareCounters()\nrows=[];snap={};names=")
s=s.replace("for orbit in ['static','kepler']:","for orbit in ['kepler']:")
s=s.replace("funcs={'value':native,'jax_likelihood':lambda:block(lv(v)),'likelihood_gradient':lambda:block(vg(v)),'geometry':geom}","funcs={'value':native,'likelihood_gradient':lambda:block(vg(v))}")
a=s.index('   levels=');b=s.index('\nnp.savez_compressed',a)
s=s[:a]+'''   for rep in range(7):
    for policy in ([0,1] if rep%2==0 else [1,0]):
     meter.stage_reset(0);meter.stage_root_policy(policy)
     counters.start();start=time.perf_counter();cpu=time.process_time();out=f();block(out);elapsed=time.perf_counter()-start;cpu=time.process_time()-cpu;counts=counters.stop()
     assert counts['counter_coverage_valid']
     if kind=='value':snap[key+'__policy'+str(policy)]=np.concatenate([a.magnifications for a in out])
     else:
      snap[key+'__policy'+str(policy)+'__loss']=np.asarray(out[0]);snap[key+'__policy'+str(policy)+'__gradient']=np.asarray(out[1])
     rows.append({'orbit':orbit,'ld':profile,'kind':kind,'policy':policy,'rep':rep,'seconds':elapsed,'cpu_seconds':cpu,**counts})
   meter.stage_root_policy(0)
   (E/(tag+'-rows.json')).write_text(json.dumps(rows,indent=2));print(orbit,profile,kind,'done',flush=True)
''' +s[b:]
(E/'run-paired.py').write_text(s)
