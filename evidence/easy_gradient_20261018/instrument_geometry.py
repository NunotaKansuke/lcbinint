from pathlib import Path
R=Path(__file__).resolve().parents[2];O=Path(__file__).resolve().parent
T=O/'instrumented/lcbinint/magnification/algebraic_boundary'
def wrap(s,needle,idx):
 start=0
 while True:
  a=s.find(needle,start)
  if a<0:break
  b=s.index('(',a);level=1;j=b+1
  while level:
   if s[j]=='(':level+=1
   elif s[j]==')':level-=1
   j+=1
  call=s[a:j];rep=f'meter::measure({idx},[&](){{return {call};}})';s=s[:a]+rep+s[j:];start=a+len(rep)
 return s
p=T/'fused_gradient.cpp';s=(R/'src/lcbinint/magnification/algebraic_boundary/fused_gradient.cpp').read_text()
for name,i in [('kernel::epoch_seeded_radial_frontier(',8),('kernel::epoch_adaptive(',10)]:s=wrap(s,name,i)
p.write_text('#include "meter.hpp"\n'+s)
p=T/'tangent/seeded_radial_frontier.hpp';s=wrap(p.read_text(),'geometry_experiment::detect(',9);s=wrap(s,'flux_adaptive_integrate(p,u,topo,extra_cfg',6);p.write_text('#include "meter.hpp"\n'+s)
