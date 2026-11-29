#include "lcbinint/magnification/algebraic_boundary/triple/shape_transport.hpp"
#include <iostream>
using namespace lcbinint::algebraic_boundary::triple;
int main(){int count=0;double worst=0;for(int k=0;k<20;++k){const std::array<double,3> roots{{-.8+.01*k,-.1+.006*k,.7+.02*k}};const double a=roots[0],b=roots[1],c=roots[2];auto actual=shape_gradient_detail::cubic_candidates({-a*b*c,a*b+a*c+b*c,-a-b-c,1});if(!actual||actual->size()!=3)return 1;for(int j=0;j<3;++j){worst=std::max(worst,std::abs((*actual)[j]-roots[j]));++count;}}
 auto linear=shape_gradient_detail::cubic_candidates({-2,1,0,0});if(!linear||linear->size()!=1||(*linear)[0]!=2)return 2;auto quadratic=shape_gradient_detail::cubic_candidates({-2,1,1,0});if(!quadratic||quadratic->size()!=2||std::abs((*quadratic)[0]+2)>1e-12||std::abs((*quadratic)[1]-1)>1e-12)return 3;if(shape_gradient_detail::cubic_candidates({-1,3,-3,1}))return 4;
 std::cout<<count<<" cubic roots max error "<<worst<<", linear/quadratic and repeated-root fallback checks\n";return worst<1e-12?0:1;}
