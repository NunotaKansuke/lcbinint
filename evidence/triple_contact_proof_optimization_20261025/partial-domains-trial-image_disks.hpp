#pragma once
#include "geometry.hpp"
#include <algorithm>
#include <optional>
#if defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize ("no-fast-math","fp-contract=off")
#endif
namespace lcbinint::algebraic_boundary::triple::regular_support_detail {
// Shared full-source contraction witnesses for regular and crossing images.
constexpr double dm=4*std::numeric_limits<double>::epsilon();
constexpr double eps=1024*std::numeric_limits<double>::epsilon();
constexpr double pi=3.14159265358979323846;
struct Disk {Complex z,w;double r=0,h=0;};
inline std::optional<Disk> image_ball(Complex z,const Geometry&p){
 auto l=p.lenses();auto m=p.masses();std::array<double,3> distances{};Complex g=z-Complex(p.X,p.Y),shear{};double shear_condition=0;double condition=1+std::abs(z)+std::hypot(p.X,p.Y),limit=INFINITY;
 for(int j=0;j<3;++j){distances[j]=std::abs(z-l[j]);auto inv=inverse_conjugate(z-l[j]);g-=m[j]*inv;shear+=m[j]*inv*inv;condition+=(m[j]+.01)*std::abs(inv);shear_condition+=(m[j]+.01)*std::norm(inv);limit=std::min(limit,.45*distances[j]);}
 double det=1-std::norm(shear),normA=(1+std::abs(shear))/std::abs(det);if(!std::isfinite(normA))return std::nullopt;
 double beta=std::abs((g-shear*std::conj(g))/det)+normA*(p.rho+eps*condition);
 double r=1.25*beta;bool ok=false;
 for(int attempt=0;attempt<48&&r<limit;++attempt,r*=1.25){double q=eps*normA*(1+shear_condition);for(int j=0;j<3;++j){double d=distances[j]-r;q+=2*normA*(m[j]+dm)*r/(d*d*d);}if(beta+q*r<r*(1-eps)&&q<1-eps){ok=true;break;}}
 if(!ok)return std::nullopt;return Disk{z,{},r,0};
}
inline Complex solve_image(Complex z,Complex target,const Geometry&p){auto l=p.lenses();auto m=p.masses();for(int i=0;i<20;++i){Complex f=z-target,shear{};for(int j=0;j<3;++j){auto v=inverse_conjugate(z-l[j]);f-=m[j]*v;shear+=m[j]*v*v;}double det=1-std::norm(shear);if(det==0)break;auto step=(f-shear*std::conj(f))/det;if(!std::isfinite(std::abs(step)))break;double length=std::abs(step);if(length>.1){step*=.1/length;length=.1;}z-=step;if(length<2e-15*(1+std::abs(z)))break;}return z;}
}

#if defined(__GNUC__)
#pragma GCC pop_options
#endif
