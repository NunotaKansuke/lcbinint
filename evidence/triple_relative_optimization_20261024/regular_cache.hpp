#pragma once
#include "lcbinint/magnification/algebraic_boundary/triple/geometry.hpp"
#include "lcbinint/math/polynomial_roots.hpp"
#include <vector>
#include <optional>
#include <algorithm>
namespace regular_cache_probe {
using namespace lcbinint::algebraic_boundary::triple;
constexpr double dm=4*std::numeric_limits<double>::epsilon();
constexpr double eps=1024*std::numeric_limits<double>::epsilon();
constexpr double pi=3.14159265358979323846;
struct Disk {Complex z,w;double r=0,h=0;};
using Poly=std::vector<Complex>;
inline Poly mul(const Poly&a,const Poly&b){Poly c(a.size()+b.size()-1);for(size_t i=0;i<a.size();++i)for(size_t j=0;j<b.size();++j)c[i+j]+=a[i]*b[j];return c;}
inline Poly critical(const Geometry&p,double phi){auto l=p.lenses();auto m=p.masses();Poly all{1};for(auto z:l)all=mul(all,{z*z,-2.*z,1.});Poly c=all;for(auto&v:c)v*=-std::polar(1.,phi);for(int j=0;j<3;++j){Poly a{1};for(int k=0;k<3;++k)if(k!=j)a=mul(a,{l[k]*l[k],-2.*l[k],1.});for(size_t k=0;k<a.size();++k)c[k]+=m[j]*a[k];}return c;}
inline std::pair<Complex,Complex> kappa(Complex z,const Geometry&p){Complex k{},d{};auto l=p.lenses();auto m=p.masses();for(int j=0;j<3;++j){auto inv=1./(z-l[j]);k+=m[j]*inv*inv;d-=2.*m[j]*inv*inv*inv;}return {k,d};}
inline std::vector<Disk> cover(const Geometry&p,double phi,double half,std::vector<Complex>&roots){
 const auto l=p.lenses();const auto m=p.masses();const auto phase=std::polar(1.,phi);
 if(roots.size()!=6){lcbinint::math::PolynomialRootSolver solver;roots=solver.solve(critical(p,phi)).roots;}
 if(roots.size()!=6)return {};
 for(auto&z:roots)for(int i=0;i<8;++i){auto[k,d]=kappa(z,p);if(std::abs(d)==0)return {};auto step=(k-phase)/d;z-=step;if(std::abs(step)<8e-16*(1+std::abs(z)))break;}
 std::vector<Disk> out;
 for(int i=0;i<6;++i){auto z=roots[i];auto[k,d]=kappa(z,p);double deriv=std::abs(d);if(!(deriv>0&&std::isfinite(deriv)))return {};
  double limit=INFINITY,condition=1,dc=0;for(int j=0;j<3;++j){double a=std::abs(z-l[j]);limit=std::min(limit,.45*a);condition+=(m[j]+.01)/(a*a);dc+=2*(m[j]+.01)/(a*a*a);}
  for(int j=0;j<6;++j)if(i!=j)limit=std::min(limit,.45*std::abs(z-roots[j]));
  const double beta=(std::abs(k-phase)+2*std::sin(half/2)+eps*condition)/deriv;
  double r=std::max(1.3*beta,eps*(1+std::abs(z)));bool ok=false;
  for(int attempt=0;attempt<48&&r<limit;++attempt,r*=1.3){double q=eps*(1+dc)/deriv;for(int j=0;j<3;++j){double lower=std::abs(z-l[j])-r;q+=6*(m[j]+dm)*r/(lower*lower*lower*lower*deriv);}if(beta+q*r<r*(1-eps)&&q<1-eps){ok=true;break;}}
  if(!ok)return {};
  Complex w=z;double h=r,cond=1+std::abs(z);for(int j=0;j<3;++j){double a=std::abs(z-l[j]);w-=m[j]/std::conj(z-l[j]);h+=(m[j]+dm)*r/(a*(a-r));cond+=(m[j]+.01)/(a-r);}
  h=h*(1+eps)+eps*(cond+std::abs(w));out.push_back({z,w,r,h});
 }
 return out;
}
struct Node {double phi,half;int depth,left=-1;bool ready=false;std::vector<Complex> roots;std::vector<Disk> disks,ends[2];};
class Tree {
 Geometry geometry_;std::vector<Node> nodes_;
 bool visit(int id,Complex source,double rho,int&budget,double&angle,double&uncertainty){
  if(!nodes_[id].ready){if(--budget<0)return false;auto&n=nodes_[id];n.disks=cover(geometry_,n.phi,n.half,n.roots);n.ready=true;}
  auto&n=nodes_[id];bool clear=n.disks.size()==6;
  if(clear)for(auto d:n.disks){double distance=std::abs(d.w-source);if(distance-d.h<=rho+eps*(1+distance+rho)){clear=false;break;}}
  if(clear){
   if(n.ends[0].empty())for(int side=0;side<2;++side){auto roots=n.roots;n.ends[side]=cover(geometry_,n.phi+(side?1:-1)*n.half,0,roots);if(n.ends[side].size()!=6){n.ends[0].clear();n.ends[1].clear();return false;}for(int j=0;j<6;++j)if(std::abs(n.ends[side][j].z-n.disks[j].z)+n.ends[side][j].r>=n.disks[j].r){n.ends[0].clear();n.ends[1].clear();return false;}}
   for(int j=0;j<6;++j){auto a=n.ends[0][j],b=n.ends[1][j];auto u=a.w-source,v=b.w-source;const auto cross=std::conj(u)*v;angle+=std::atan2(cross.imag(),cross.real());uncertainty+=2*a.h/std::abs(u)+2*b.h/std::abs(v)+eps;}
   return true;
  }
  for(auto d:n.disks)if(std::abs(d.w-source)<rho-eps*(1+rho+std::abs(source)))return false;
  if(n.depth>=18)return false;
  if(n.left<0){if(nodes_.size()>8190)return false;auto phi=n.phi,half=n.half*.5;auto depth=n.depth+1;auto roots=n.roots;int left=nodes_.size();nodes_[id].left=left;nodes_.push_back({phi-half,half,depth,-1,false,roots});nodes_.push_back({phi+half,half,depth,-1,false,roots});}
  int left=nodes_[id].left;
  return visit(left,source,rho,budget,angle,uncertainty)&&visit(left+1,source,rho,budget,angle,uncertainty);
 }
public:
 explicit Tree(const Geometry&p):geometry_(p){for(int j=0;j<32;++j)nodes_.push_back({2*pi*(j+.5)/32,pi/32,0});}
 int count(Complex source,double rho,int budget=256){if(!(rho>0) || !std::isfinite(rho+source.real()+source.imag()))return -1;double angle=0,error=0;for(int j=0;j<32;++j)if(!visit(j,source,rho,budget,angle,error))return -1;double winding=std::round(angle/(2*pi));if(std::abs(angle/(2*pi)-winding)+error/(2*pi)>.1)return -1;int count=4+2*int(winding);return count>=4&&count<=10?count:-1;}
 size_t nodes()const{return nodes_.size();}
};
inline std::optional<Disk> image_ball(Complex z,const Geometry&p){
 auto l=p.lenses();auto m=p.masses();Complex g=z-Complex(p.X,p.Y),shear{};double shear_condition=0;double condition=1+std::abs(z)+std::hypot(p.X,p.Y),limit=INFINITY;
 for(int j=0;j<3;++j){auto inv=1./std::conj(z-l[j]);g-=m[j]*inv;shear+=m[j]*inv*inv;condition+=(m[j]+.01)*std::abs(inv);shear_condition+=(m[j]+.01)*std::norm(inv);limit=std::min(limit,.45*std::abs(z-l[j]));}
 double det=1-std::norm(shear),normA=(1+std::abs(shear))/std::abs(det);if(!std::isfinite(normA))return std::nullopt;
 double beta=std::abs((g-shear*std::conj(g))/det)+normA*(p.rho+eps*condition);
 double r=1.25*beta;bool ok=false;
 for(int attempt=0;attempt<48&&r<limit;++attempt,r*=1.25){double q=eps*normA*(1+shear_condition);for(int j=0;j<3;++j){double d=std::abs(z-l[j])-r;q+=2*normA*(m[j]+dm)*r/(d*d*d);}if(beta+q*r<r*(1-eps)&&q<1-eps){ok=true;break;}}
 if(!ok)return std::nullopt;return Disk{z,{},r,0};
}
inline std::optional<std::pair<double,double>> component_magnification_bounds(const Disk&ball,const Geometry&p){
 auto l=p.lenses();auto m=p.masses();Complex k{};double delta=0,condition=1;
 for(int j=0;j<3;++j){double d=std::abs(ball.z-l[j]),lo=d-ball.r;if(!(lo>0))return std::nullopt;auto inv=1./std::conj(ball.z-l[j]);k+=m[j]*inv*inv;delta+=2*(m[j]+dm)*ball.r/(lo*lo*lo);condition+=(m[j]+.01)/(lo*lo);}
 delta+=eps*condition;double lower=std::max(0.,std::abs(k)-delta),upper=std::abs(k)+delta;
 if(lower<=1 && upper>=1)return std::nullopt;
 double a=std::abs(1-lower*lower),b=std::abs(1-upper*upper);
 double detlo=std::min(a,b)-eps*(1+upper*upper),dethi=std::max(a,b)+eps*(1+upper*upper);
 if(!(detlo>0 && std::isfinite(dethi)))return std::nullopt;
 return std::make_pair(std::nextafter(1/dethi,0.),std::nextafter(1/detlo,INFINITY));
}
struct ImageDomain {std::vector<Disk> disks;bool complete=false;int arcs=0;};
inline ImageDomain boundary_disks(const Geometry& p,const std::vector<Complex>& proposals) {
 ImageDomain out;
 struct Arc {double phi,half;int depth;};std::vector<Arc> pending;
 for(int i=0;i<8;++i)pending.push_back({2*pi*(i+.5)/8,pi/8,0});
 while(!pending.empty()) {
  if(++out.arcs>256)return out;
  auto a=pending.back();pending.pop_back();Geometry local=p;
  auto center=Complex(p.X,p.Y)+std::polar(p.rho,a.phi);local.X=center.real();local.Y=center.imag();
  local.rho=2*p.rho*std::sin(a.half/2)+eps*(1+std::abs(center)+p.rho);
  std::vector<Disk> balls;bool ok=true;
  for(auto z:proposals) {
   for(int iter=0;iter<16;++iter) {
    Complex f=z-center,shear{};auto l=p.lenses();auto m=p.masses();
    for(int j=0;j<3;++j){auto v=1./std::conj(z-l[j]);f-=m[j]*v;shear+=m[j]*v*v;}
    double det=1-std::norm(shear);if(det==0)break;
    auto step=(f-shear*std::conj(f))/det;if(!std::isfinite(std::abs(step)))break;
    if(std::abs(step)>.1)step*=.1/std::abs(step);z-=step;
    if(std::abs(step)<1e-14*(1+std::abs(z)))break;
   }
   auto ball=image_ball(z,local);if(!ball){ok=false;break;}
   for(auto b:balls)if(std::abs(b.z-ball->z)<=b.r+ball->r){ok=false;break;}
   if(!ok)break;balls.push_back(*ball);
  }
  if(ok)out.disks.insert(out.disks.end(),balls.begin(),balls.end());
  else {if(a.depth>=10)return out;pending.push_back({a.phi-a.half*.5,a.half*.5,a.depth+1});pending.push_back({a.phi+a.half*.5,a.half*.5,a.depth+1});}
 }
 out.complete=true;return out;
}

}
