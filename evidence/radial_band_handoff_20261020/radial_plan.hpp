#pragma once
#include "lcbinint/magnification/algebraic_boundary/radial_support_seeds.hpp"
namespace radial_plan_experiment {
using namespace lcbinint::algebraic_boundary;
using namespace lcbinint::algebraic_boundary::exact_support_detail;
// Exact Rees classification: only radial occupancy is needed, not angular roots.
inline int count(std::array<Dyadic,5> p,int discriminant_sign) {
 if(p[4].n==0){p={p[4],-p[3],p[2],-p[1],p[0]};if(p[4].n==0)return -1;}
 const auto a=p[4],b=p[3],c=p[2],d=p[1],e=p[0];
 const auto a2=a*a,b2=b*b,c2=c*c;
 if(discriminant_sign<0)return 2;if(discriminant_sign==0)return -1;
 const auto P=Dyadic(8)*a*c-Dyadic(3)*b2;
 if(P.n>0)return 0;
 const auto D=Dyadic(64)*a2*a*e-Dyadic(16)*a2*c2+Dyadic(16)*a*b2*c-Dyadic(16)*a2*b*d-Dyadic(3)*b2*b2;
 return P.n<0&&D.n<0?4:0;
}
struct Plan {bool completed=false;std::vector<double> radii;std::vector<int> counts;std::vector<std::array<double,4>> bands;};
inline Plan make(const PrimaryFrame& pf) {
 Plan out;auto roots=isolate(pf);if(!roots.completed)return out;
 if(roots.boxes.empty())return out;
 // Every retained root must be simple; atoms need a separate multiplicity proof.
 for(const auto& root:roots.boxes)if(root.lo==root.hi||root.b[0]==0||root.b[14]==0)return out;
 const int power=radial_domain_power(pf);if(power<0)return out;
 struct Cell{double lo,hi,r;bool occupied;};std::vector<Cell> cells;
 double left=0;
 auto sample=[&](double lo,double hi,int discriminant_sign){
  if(!(hi>lo))return false;
  const double R=std::sqrt(.5*(lo+hi));const __float128 square=(__float128)R*R;
  if(!(square>lo&&square<hi)||R==pf.a)return false;
  int n=2;bool occupied=true;
  if(discriminant_sign>0){auto p=angular_coefficients(R,pf);n=count(p,discriminant_sign);if(n<0)return false;occupied=n>0||p[0].n>0;}
  cells.push_back({lo,hi,R,occupied});out.radii.push_back(R);out.counts.push_back(n);return true;
 };
 for(const auto& root:roots.boxes){if(!sample(left,root.lo,root.b[0]>0?1:-1))return out;left=root.hi;}
 if(!sample(left,std::ldexp(1.,power),roots.boxes.back().b[14]>0?1:-1))return out;
 for(std::size_t i=0;i<cells.size();++i){if(!cells[i].occupied)continue;const auto begin=i;while(i+1<cells.size()&&cells[i+1].occupied)++i;if(begin==0||i+1==cells.size())return out;
  out.bands.push_back({std::sqrt(cells[begin].lo),std::sqrt(cells[i].hi),std::sqrt(cells[begin-1].hi),std::sqrt(cells[i+1].lo)});
 }
 out.completed=!out.bands.empty();return out;
}
}
