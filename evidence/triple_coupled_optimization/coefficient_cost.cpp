#include "lcbinint/magnification/algebraic_boundary/triple/root_pair.hpp"
#include <memory>
namespace tr=lcbinint::algebraic_boundary::triple;
using Cache=tr::root_pair_detail::RadialCache<8>;
__attribute__((noinline)) std::unique_ptr<Cache> prepare(const tr::Geometry& p){return std::make_unique<Cache>(p);}
extern "C" double coefficient_workload(const double* p,int count,int repetitions){
 tr::Geometry g{p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7]};double sum=0;std::array<double,8> motion;for(int j=0;j<8;++j)motion[j]=.001*(j+1);
 for(int k=0;k<repetitions;++k){g.X=p[0]+k*1e-8;auto cache=prepare(g);auto primal=cache->scalar_harmonics(.91);for(auto x:primal)sum+=x.value;
  for(int r=0;r<count;++r){auto q=cache->at_harmonics(.7+.017*r,motion);for(auto x:q){sum+=x.value;for(auto d:x.dp)sum+=d;}}
 }return sum;
}
