#include "lcbinint/model/triple_lens_geometry.hpp"
#include "lcbinint/magnification/point_source_magnifier.hpp"
#include <iostream>
#include <iomanip>
#include <cmath>
using namespace lcbinint;
int main(){double t0,u0,tE,alpha,s,q,q2,sep,ang,rho,limb,tol;int n;std::cin>>t0>>u0>>tE>>alpha>>s>>q>>q2>>sep>>ang>>rho>>limb>>tol>>n;auto geo=model::make_triple_lens_geometry_vbm(s,q,sep,ang,q2);magnification::PointSourceMagnifier warm;
 for(int i=0;i<n;++i){double t;std::cin>>t;for(int phase=0;phase<2;++phase){double a=alpha+phase*2*std::acos(-1.),tau=(t-t0)/tE;SourcePosition src{tau*std::cos(a)-u0*std::sin(a),tau*std::sin(a)+u0*std::cos(a)};magnification::PointSourceMagnifier cold;auto w=warm.triple_mag0(geo,src),c=cold.triple_mag0(geo,src);std::cout<<std::setprecision(17)<<"{\"index\":"<<i<<",\"phase\":"<<phase<<",\"warm_count\":"<<w.image_count<<",\"cold_count\":"<<c.image_count<<",\"warm_mu\":"<<w.magnification<<",\"cold_mu\":"<<c.magnification<<",\"retry\":"<<w.root_used_cold_retry<<",\"wide\":"<<w.root_used_high_precision<<",\"images\":[";bool first=true;if(w.image_count<4||w.image_count%2)for(auto z:warm.triple_image_candidates_cached(geo,src)){if(!first)std::cout<<',';first=false;std::cout<<"["<<z.position.x<<','<<z.position.y<<','<<z.residual<<','<<z.jacobian_determinant<<','<<z.physical<<"]";}std::cout<<"]}\n";}}
}
