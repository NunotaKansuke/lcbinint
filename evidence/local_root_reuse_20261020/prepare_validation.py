from pathlib import Path
R=Path.cwd();E=R/'evidence/local_root_reuse_20261020';B=R/'evidence/radial_band_handoff_20261020'
s=(B/'accuracy_gate.py').read_text().replace("e=root/'evidence/radial_band_handoff_20261020'","e=root/'evidence/local_root_reuse_20261020'")
s=s.replace("[changed,prior_indices,np.linspace(0,len(t)-1,12,dtype=int)]","[prior_indices,np.linspace(0,len(t)-1,12,dtype=int),np.random.default_rng(783).choice(len(t),32,replace=False)]")
(E/'accuracy_gate.py').write_text(s)
s=(B/'changed_epoch_gradient.py').read_text()
s=s.replace("t=jnp.asarray(np.unique(np.concatenate((all_t[idx],extra))))", "t=jnp.asarray(np.unique(np.concatenate((all_t[idx],extra,all_t[np.linspace(0,len(all_t)-1,24,dtype=int)]))))")
s=s.replace("(ROOT/'evidence/radial_band_handoff_20261020/changed-epoch-gradient.json')", "(ROOT/'evidence/local_root_reuse_20261020/gradient-fd.json')")
(E/'gradient_fd.py').write_text(s)
s=(B/'qvariant_gate.py').read_text().replace('evidence/radial_band_handoff_20261020','evidence/local_root_reuse_20261020')
(E/'qvariant_gate.py').write_text(s)
