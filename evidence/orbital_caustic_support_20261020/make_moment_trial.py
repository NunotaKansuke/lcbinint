from pathlib import Path
r=Path.cwd();e=r/'evidence/orbital_caustic_support_20261020';s=(r/'src/lcbinint/magnification/algebraic_boundary/source_disk_gradient.hpp').read_text().replace('lcbinint::algebraic_boundary::source_disk_detail','lcbinint::algebraic_boundary::source_disk_moment_trial')
s=s.replace('#include "fused_gradient.hpp"','#include "lcbinint/magnification/algebraic_boundary/fused_gradient.hpp"\n#include "lcbinint/magnification/binary_caustic_tree.hpp"')
s=s.replace('double clearance=finite.binary_caustic_clearance_lower_bound(p.a,p.q,{p.xs,p.ys},0.25*p.rho);','double clearance=magnification::detail::binary_caustic_disk_clearance(p.a,p.q,{p.xs,p.ys},4*p.rho,p.rho);')
s=s.replace('for(int n:{2,4,8,16}){','for(int n:{1,2,4,8,16}){')
a=s.index('  const auto&r=disk_rule(n);');b=s.index('   for(int j=0;j<angles;',a)
s=s[:a]+'''  const int angles=4*n;const long double pi=acosl(-1.L);
  std::vector<std::pair<long double,long double>> radial;
  if(n<=2){
   const long double norm=1-limb/3.L;
   const long double m1=((1-limb)/2.L+limb*4.L/15)/norm;
   if(n==1)radial.push_back({sqrtl(m1),1.L});
   else {
    const long double m2=((1-limb)/3.L+limb*16.L/105)/norm;
    const long double m3=((1-limb)/4.L+limb*32.L/315)/norm;
    const long double var=m2-m1*m1,b=(m3-2*m1*m2+m1*m1*m1)/var;
    const long double gap=sqrtl((m1-b)*(m1-b)+4*var);
    const long double lo=(m1+b-gap)/2,hi=(m1+b+gap)/2;
    const long double w=(hi-m1)/gap;
    radial.push_back({sqrtl(lo),w});radial.push_back({sqrtl(hi),1-w});
   }
  }else{const auto&r=disk_rule(n);for(int i=0;i<n;++i){const long double z=r.x[i];radial.push_back({sqrtl(1-z*z),2*z*r.w[i]*(1-limb+limb*z)/(1-limb/3.L)});}}
  long double value=0;std::array<long double,5> grad{};
  for(const auto& rw:radial){long double rr=rw.first;
   const long double weight=rw.second/angles;
'''+s[b:]
s=s.replace('if(n>2&&fabsl(value-previous)','if(n>1&&fabsl(value-previous)');(e/'moment_trial.hpp').write_text(s)
