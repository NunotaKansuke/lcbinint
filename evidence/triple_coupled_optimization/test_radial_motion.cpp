#include "lcbinint/magnification/algebraic_boundary/triple/gradient_radial_chart.hpp"
#include <iostream>
using namespace lcbinint::algebraic_boundary::triple;
int main(){Geometry p{.1,.15,.15,.2,.08,1.,-.4,.6};double Geometry::* fields[]={&Geometry::X,&Geometry::Y,&Geometry::rho,&Geometry::m1,&Geometry::m2,&Geometry::a,&Geometry::bx,&Geometry::by};int count=0;double worst=0;
 for(double r:{.45,.65,.85,1.05,1.25})for(double angle:{-2.,-1.,0.,1.,2.}){const auto pair=shape_gradient_detail::radial_complex_pair(r,angle,.25,1.5,p,true);if(!pair||!pair->material)continue;
  for(int j=0;j<8;++j)for(double h:{1e-5,3e-6}){auto a=p,b=p;a.*fields[j]+=h;b.*fields[j]-=h;const auto plus=shape_gradient_detail::radial_complex_pair(r,angle,.25,1.5,a),minus=shape_gradient_detail::radial_complex_pair(r,angle,.25,1.5,b);if(!plus||!minus||std::abs(plus->center-pair->center)>.01||std::abs(minus->center-pair->center)>.01)continue;
   for(auto x:{std::pair<double,double>{pair->center_motion[j],(plus->center-minus->center)/(2*h)},std::pair<double,double>{pair->scale_motion[j],(plus->scale-minus->scale)/(2*h)}}){worst=std::max(worst,std::abs(x.first-x.second)/(1+std::abs(x.second)));++count;}
  }
 }std::cout<<count<<" stationary radial-root derivatives max scaled FD difference "<<worst<<"\n";return count>=32&&worst<2e-6?0:1;}
