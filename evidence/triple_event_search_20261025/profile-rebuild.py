"""Rebuild diagnostic-only timing, never used for the final kernel comparison."""
import pathlib,shutil,sys,subprocess,os
P=pathlib.Path(__file__).resolve().parent;R=P.parents[1];mode=sys.argv[1];assert mode in ['before','after']
dst=P/f'profile-repro-{mode}'/'lcbinint/magnification/algebraic_boundary';shutil.copytree(R/'src/lcbinint/magnification/algebraic_boundary',dst,dirs_exist_ok=True)
if mode=='before':
 for name in ['radial_events.hpp','event_surface.hpp']:(dst/'triple'/name).write_bytes((P/(name+'.before')).read_bytes())
f=dst/'triple/radial_events.hpp';s=f.read_text()
for i,signature in enumerate(['inline bool physical_exclusion(', 'inline Proof prove_physical(', 'inline Proof prove_surface(', 'inline Proof prove_quad(']):
 k=s.index(signature);j=s.index('{',k);s=s[:j+1]+f'profile::Scope measured({i});'+s[j+1:]
f.write_text(s)
f=dst/'triple/event_surface.hpp';s=f.read_text()
for i,signature in [(4,'inline Tensor radial_base('),(5,'inline Tensor angular_chart('),(6,'inline std::pair<Tensor,Tensor> split('),(7,'inline Tensor restrict(')]:
 k=s.index(signature);j=s.index('{',k);s=s[:j+1]+f'profile::Scope measured({i});'+s[j+1:]
f.write_text(s)
env=os.environ.copy();env['TMPDIR']=str(P/'compiler-tmp')
cmd=['c++','-O3','-DNDEBUG','-std=c++17','-fno-fast-math','-ffp-contract=off','-include',str(P/'profile.hpp'),'-I'+str(dst.parents[2]),'-I'+str(R/'src'),str(P/'profile.cpp'),'-lquadmath','-o',str(P/f'profile-rebuilt-{mode}')]
print(cmd,flush=True);subprocess.run(cmd,cwd=R,env=env,check=True)
subprocess.run(['taskset','-c','0',str(P/f'profile-rebuilt-{mode}')],input='0.1 0.15 0.15 0.2 0.08 1 -0.4 0.6\n',text=True,check=True)
