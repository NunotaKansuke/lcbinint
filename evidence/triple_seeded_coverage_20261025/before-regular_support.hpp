#pragma once
// Geometry-only critical-curve enclosures adapted from the binary caustic
// tree. Source queries and boundary-branch work never cache a flux value.
// A refused enclosure/count/branch proof leaves the full event planner in
// charge. See docs/design/triple-algebraic-integration-plan.md.
#include "lcbinint/magnification/algebraic_boundary/triple/geometry.hpp"
#include "lcbinint/math/polynomial_roots.hpp"
#include <vector>
#include <optional>
#include <algorithm>
#if defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize ("no-fast-math","fp-contract=off")
#endif
namespace lcbinint::algebraic_boundary::triple::regular_support_detail {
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
 if(roots.size()!=6){auto coefficients=critical(p,phi);for(auto c:coefficients)if(!std::isfinite(c.real()) || !std::isfinite(c.imag()))return {};lcbinint::math::PolynomialRootSolver solver;roots=solver.solve(coefficients).roots;}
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
  h=h*(1+eps)+eps*(cond+std::abs(w));
  if(!std::isfinite(w.real()) || !std::isfinite(w.imag()) || !std::isfinite(h) || !(h>=0))return {};
  out.push_back({z,w,r,h});
 }
 return out;
}
struct Node {double phi,half;int depth,left=-1;bool ready=false;std::vector<Complex> roots;std::vector<Disk> disks,ends[2];};
class Tree {
 Geometry geometry_;std::vector<Node> nodes_;
 Complex witness_source_{};double witness_clearance_=0;int witness_count_=-1;std::size_t witness_hits_=0;
 bool visit(int id,Complex source,double rho,int&budget,double&angle,double&uncertainty,double&clearance){
  if(!nodes_[id].ready){if(--budget<0)return false;auto&n=nodes_[id];n.disks=cover(geometry_,n.phi,n.half,n.roots);n.ready=true;}
  auto&n=nodes_[id];bool clear=n.disks.size()==6;
  if(clear)for(auto d:n.disks){double distance=std::abs(d.w-source);if(distance-d.h<=rho+eps*(1+distance+rho)){clear=false;break;}}
  if(clear){
   for(auto disk:n.disks) {
    const double distance=std::abs(disk.w-source);
    clearance=std::min(clearance,distance-disk.h-eps*(1+distance+disk.h+std::abs(source)));
   }
   if(n.ends[0].empty())for(int side=0;side<2;++side){auto roots=n.roots;n.ends[side]=cover(geometry_,n.phi+(side?1:-1)*n.half,0,roots);if(n.ends[side].size()!=6){n.ends[0].clear();n.ends[1].clear();return false;}for(int j=0;j<6;++j)if(std::abs(n.ends[side][j].z-n.disks[j].z)+n.ends[side][j].r>=n.disks[j].r){n.ends[0].clear();n.ends[1].clear();return false;}}
   for(int j=0;j<6;++j){auto a=n.ends[0][j],b=n.ends[1][j];auto u=a.w-source,v=b.w-source;const auto cross=std::conj(u)*v;angle+=std::atan2(cross.imag(),cross.real());uncertainty+=2*a.h/std::abs(u)+2*b.h/std::abs(v)+eps;}
   return true;
  }
  for(auto d:n.disks)if(std::abs(d.w-source)<rho-eps*(1+rho+std::abs(source)))return false;
  if(n.depth>=18)return false;
  if(n.left<0){if(nodes_.size()>8190)return false;auto phi=n.phi,half=n.half*.5;auto depth=n.depth+1;auto roots=n.roots;int left=nodes_.size();nodes_[id].left=left;nodes_.push_back({phi-half,half,depth,-1,false,roots});nodes_.push_back({phi+half,half,depth,-1,false,roots});}
  int left=nodes_[id].left;
  return visit(left,source,rho,budget,angle,uncertainty,clearance)&&visit(left+1,source,rho,budget,angle,uncertainty,clearance);
 }
public:
 explicit Tree(const Geometry&p):geometry_(p){for(int j=0;j<32;++j)nodes_.push_back({2*pi*(j+.5)/32,pi/32,0});}
 int count(Complex source,double rho,int budget=256){
  if(!(rho>0) || !std::isfinite(rho+source.real()+source.imag()))return -1;
  // The same witness-clearance reuse as BinaryCausticTree. This caches
  // a topology count in a caustic-free disk, never a source flux or plan.
  const double moved=std::abs(source-witness_source_);
  const double available=witness_clearance_-moved-eps*(1+witness_clearance_+moved+std::abs(source)+std::abs(witness_source_));
  if(witness_count_>=4 && available>rho){++witness_hits_;return witness_count_;}
  double angle=0,error=0,clearance=INFINITY;
  for(int j=0;j<32;++j)if(!visit(j,source,rho,budget,angle,error,clearance))return -1;
  if(!std::isfinite(angle) || !std::isfinite(error) || !std::isfinite(clearance))return -1;
  const double winding=std::round(angle/(2*pi));
  if(winding<0 || winding>3 || std::abs(angle/(2*pi)-winding)+error/(2*pi)>.1)return -1;
  const int count=4+2*int(winding);
  if(count<4 || count>10 || !(clearance>rho))return -1;
  witness_source_=source;witness_clearance_=clearance;witness_count_=count;return count;
 }
 std::size_t witness_hits()const{return witness_hits_;}
 size_t nodes()const{return nodes_.size();}
};
inline std::optional<Disk> image_ball(Complex z,const Geometry&p){
 auto l=p.lenses();auto m=p.masses();std::array<double,3> distances{};Complex g=z-Complex(p.X,p.Y),shear{};double shear_condition=0;double condition=1+std::abs(z)+std::hypot(p.X,p.Y),limit=INFINITY;
 for(int j=0;j<3;++j){distances[j]=std::abs(z-l[j]);auto inv=inverse_conjugate(z-l[j]);g-=m[j]*inv;shear+=m[j]*inv*inv;condition+=(m[j]+.01)*std::abs(inv);shear_condition+=(m[j]+.01)*std::norm(inv);limit=std::min(limit,.45*distances[j]);}
 double det=1-std::norm(shear),normA=(1+std::abs(shear))/std::abs(det);if(!std::isfinite(normA))return std::nullopt;
 double beta=std::abs((g-shear*std::conj(g))/det)+normA*(p.rho+eps*condition);
 double r=1.25*beta;bool ok=false;
 for(int attempt=0;attempt<48&&r<limit;++attempt,r*=1.25){double q=eps*normA*(1+shear_condition);for(int j=0;j<3;++j){double d=distances[j]-r;q+=2*normA*(m[j]+dm)*r/(d*d*d);}if(beta+q*r<r*(1-eps)&&q<1-eps){ok=true;break;}}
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

}

#include "lcbinint/magnification/algebraic_boundary/triple/radial_events.hpp"
namespace lcbinint::algebraic_boundary::triple::regular_support_detail {
using I=angular_detail::I<double>;template<class T>using C=coefficient_detail::C<T>;
inline Complex solve_image(Complex z,Complex target,const Geometry&p){auto l=p.lenses();auto m=p.masses();for(int i=0;i<20;++i){Complex f=z-target,shear{};for(int j=0;j<3;++j){auto v=inverse_conjugate(z-l[j]);f-=m[j]*v;shear+=m[j]*v*v;}double det=1-std::norm(shear);if(det==0)break;auto step=(f-shear*std::conj(f))/det;if(!std::isfinite(std::abs(step)))break;double length=std::abs(step);if(length>.1){step*=.1/length;length=.1;}z-=step;if(length<2e-15*(1+std::abs(z)))break;}return z;}
inline std::optional<Disk> branch_at(double phi,Complex anchor,const Geometry&p){auto target=Complex(p.X,p.Y)+std::polar(p.rho,phi);auto z=solve_image(anchor,target,p);Geometry local=p;local.X=target.real();local.Y=target.imag();local.rho=eps*(1+std::abs(target)+p.rho);return image_ball(z,local);}
// A(z)=z-kappa(z)*conj(z)=w-sum(m_j*conj(l_j)/conj(z-l_j)^2).
// Multiplying d|z|^2/dphi by det(J) cancels its ill-conditioned inverse.
// The primary lens at l_0=0 cancels exactly from U and T below.
template<class T> std::optional<std::pair<T,T>> stationary_motion(C<T> z,T phase_re,T phase_im,const Geometry&p){
 auto l=p.lenses();std::array<T,3>m{T(1)-T(p.m1)-T(p.m2),T(p.m1),T(p.m2)};C<T>k{},U{},third{};
 for(int j=0;j<3;++j){C<T>d=coefficient_detail::conj(z-C<T>{T(l[j].real()),T(l[j].imag())});T norm=d.re*d.re+d.im*d.im;if(!physical_detail::positive_value(norm))return std::nullopt;C<T>v=coefficient_detail::conj(d)*C<T>{physical_detail::reciprocal_value(norm)};k=k+C<T>{m[j]}*v*v;if(j){C<T>weight{m[j]*T(l[j].real()),-m[j]*T(l[j].imag())};U=U+weight*v*v;third=third+weight*v*v*v;}}
 T det=T(1)-k.re*k.re-k.im*k.im,inverse;
 if constexpr(std::is_same_v<T,I>){if(!det.valid() || std::abs(det.sign())!=1)return std::nullopt;inverse={interval_detail::down(1/det.hi),interval_detail::up(1/det.lo)};}else{if(det==0)return std::nullopt;inverse=1/det;}
 C<T>wp{-T(p.rho)*phase_im,T(p.rho)*phase_re},wpp{-T(p.rho)*phase_re,-T(p.rho)*phase_im};
 C<T>zp=(wp-k*coefficient_detail::conj(wp))*C<T>{inverse};C<T>offset=C<T>{T(p.X),T(p.Y)}-U;
 return std::make_pair((coefficient_detail::conj(offset)*wp).re,(coefficient_detail::conj(offset)*wpp+C<T>{T(2)}*coefficient_detail::conj(third*coefficient_detail::conj(zp))*wp).re);
}
inline std::optional<std::pair<I,I>> interval_arc_motion(const Disk&d,double phi,double half,const Geometry&p){const double delta=2*std::sin(half*.5)+eps;const auto e=std::polar(1.,phi);const C<I>z{{d.z.real()-d.r,d.z.real()+d.r},{d.z.imag()-d.r,d.z.imag()+d.r}};return stationary_motion(z,I(e.real()-delta,e.real()+delta),I(e.imag()-delta,e.imag()+delta),p);}
inline std::optional<std::pair<I,I>> arc_motion(const Disk& disk,double phi,double half,const Geometry&p){
 const auto z=disk.z;const double r=disk.r;auto l=p.lenses();auto m=p.masses();Complex k{},U{},third{};double dk=0,dU=0,dT=0,kc=0,uc=0,tc=0;
 for(int j=0;j<3;++j){double distance=std::abs(z-l[j]),lower=distance-r;if(!(lower>0))return std::nullopt;auto v=inverse_conjugate(z-l[j]);k+=m[j]*v*v;dk+=2*(m[j]+dm)*r/(lower*lower*lower);kc+=(m[j]+.01)/(lower*lower);if(j){auto weight=m[j]*std::conj(l[j]);U+=weight*v*v;third+=weight*v*v*v;dU+=2*m[j]*std::abs(l[j])*r/(lower*lower*lower);dT+=3*m[j]*std::abs(l[j])*r/(lower*lower*lower*lower);uc+=m[j]*std::abs(l[j])/(lower*lower);tc+=m[j]*std::abs(l[j])/(lower*lower*lower);}}
 dk+=eps*(1+kc);dU+=eps*(1+uc);dT+=eps*(1+tc);
 const double det=1-std::norm(k),normA=(1+std::abs(k))/std::abs(det),q=normA*dk;
 if(!(q<.9))return interval_arc_motion(disk,phi,half,p);
 auto inv=[&](Complex v){return (v-k*std::conj(v))/det;};const Complex phase=std::polar(1.,phi),wp=Complex(0,p.rho)*phase,wpp=-p.rho*phase;
 const double de=2*std::sin(half*.5)+eps;const Complex v=inv(wp),offset=Complex(p.X,p.Y)-U;
 const double ev=normA*(p.rho*de+dk*std::abs(v))/(1-q)+eps*(1+normA)*(1+std::abs(v));
 const Complex W=third*std::conj(v);const double eW=dT*(std::abs(v)+ev)+std::abs(third)*ev;
 const double g=std::real(std::conj(offset)*wp),gg=std::real(std::conj(offset)*wpp+2.*std::conj(W)*wp);
 const double common=std::abs(offset)*p.rho*de+dU*p.rho*(1+de);
 const double error=common+eps*(1+std::abs(g));
 const double error2=common+2*p.rho*((std::abs(W)+eW)*de+eW)+eps*(1+std::abs(gg));
 return std::make_pair(I(interval_detail::down(g-error),interval_detail::up(g+error)),I(interval_detail::down(gg-error2),interval_detail::up(gg+error2)));
}
inline bool parent_contains(const Disk&parent,const Disk&child){return std::abs(parent.z-child.z)+child.r<parent.r*(1-eps);}
inline std::optional<RadialEvent> event_from_arc(const Disk&parent,double phi,double half,const Geometry&p,double relative_tolerance=0,int* quad_events=nullptr){
 double angle=phi;Complex z=parent.z;
 for(int j=0;j<12;++j){auto image=branch_at(angle,z,p);if(!image || !parent_contains(parent,*image))return std::nullopt;z=image->z;auto e=std::polar(1.,angle);auto f=stationary_motion(C<double>{z.real(),z.imag()},e.real(),e.imag(),p);if(!f || f->second==0)return std::nullopt;double step=f->first/f->second;if(!std::isfinite(step))return std::nullopt;double next=angle-step;if(!(next>phi-half && next<phi+half))return std::nullopt;angle=next;if(std::abs(step)<1e-13)break;}
 if(relative_tolerance>0) {
  auto point=branch_at(angle,z,p);auto whole=arc_motion(parent,phi,half,p);
  if(point && whole && std::abs(whole->second.sign())==1) {
   auto value=arc_motion(*point,angle,0,p);
   double slope=std::min(std::abs(whole->second.lo),std::abs(whole->second.hi));
   double width=value?2*std::max(std::abs(value->first.lo),std::abs(value->first.hi))/slope:INFINITY;
   width=std::max(width,64*std::numeric_limits<double>::epsilon()*(1+std::abs(angle)));
   for(int attempt=0;attempt<5 && std::abs(angle-phi)+width<half;++attempt,width*=2) {
    auto left=branch_at(angle-width,z,p),right=branch_at(angle+width,z,p);
    if(!left || !right || !parent_contains(parent,*left) || !parent_contains(parent,*right))continue;
    auto a=arc_motion(*left,angle-width,0,p),b=arc_motion(*right,angle+width,0,p);
    if(!a || !b || a->first.sign()*b->first.sign()!=-1)continue;
    Geometry local=p;auto target=Complex(p.X,p.Y)+std::polar(p.rho,angle);local.X=target.real();local.Y=target.imag();local.rho=2*p.rho*std::sin(width*.5)+eps*(1+std::abs(target)+p.rho);
    auto cover=image_ball(z,local);
    if(!cover || !parent_contains(*cover,*point) || !parent_contains(parent,*point))continue;
    double R=std::abs(cover->z),lo=std::max(0.,R-cover->r-eps*(1+R)),hi=R+cover->r+eps*(1+R);
    if((hi-lo)*(hi+lo)/(p.rho*p.rho)>relative_tolerance/32)break;
    double theta=std::arg(cover->z),t=std::tan(theta*.5);bool chart=std::abs(t)>1;
    double shift=chart?pi:0;while(theta-shift>pi)shift+=2*pi;while(theta-shift<-pi)shift-=2*pi;
    double h=std::asin(cover->r/R)+eps;
    double tl=std::tan((theta-shift-h)*.5)-eps,th=std::tan((theta-shift+h)*.5)+eps;
    t=std::tan((theta-shift)*.5);
    return RadialEvent{R,t,lo,hi,chart,tl,th};
   }
  }
 }
 double r=std::abs(z),t=std::tan(std::arg(z)*.5);bool chart=std::abs(t)>1;if(chart)t=-1/t;
 for(int j=0;j<12;++j){auto f=event_detail::physical(r,t,p,chart);if(!f)return std::nullopt;double det=f->r*f->tt-f->t*f->rt;if(det==0)return std::nullopt;double dr=(-f->v*f->tt+f->t*f->t)/det,dt=(-f->r*f->t+f->rt*f->v)/det;r+=dr;t+=dt;if(std::abs(dr)+std::abs(dt)<1e-14*(1+r+std::abs(t)))break;}
 const double dr=64*std::numeric_limits<double>::epsilon()*(1+r),dt=64*std::numeric_limits<double>::epsilon()*(1+std::abs(t));event_detail::Box box{r-dr,r+dr,t-dt,t+dt,chart};auto proof=event_detail::prove_physical(box,p);
 if(proof.kind!=2){if(quad_events)++*quad_events;proof=event_detail::prove_quad(box,p);if(proof.kind!=2)return std::nullopt;}
 // The existing two-dimensional proof encloses a physical stationary point.
 // Match it to the unique stationary branch in this source-phase interval.
 auto center=std::polar(r,(chart?pi:0)+2*std::atan(t));double radius=(proof.r.hi-proof.r.lo)+2*(r+dr)*(proof.t.hi-proof.t.lo)+eps*(1+r);
 if(std::abs(center-parent.z)+radius>=parent.r)return std::nullopt;
 Complex w=center-Complex(p.X,p.Y);double error=radius,condition=1+std::abs(center)+std::hypot(p.X,p.Y);auto l=p.lenses();auto m=p.masses();
 for(int j=0;j<3;++j){double d=std::abs(center-l[j]);if(d<=radius)return std::nullopt;w-=m[j]/std::conj(center-l[j]);error+=m[j]*radius/(d*(d-radius));condition+=m[j]/(d-radius);}
 error+=eps*condition;if(error>=p.rho)return std::nullopt;
 double phase=phi+std::remainder(std::arg(w)-phi,2*pi),phase_error=2*error/p.rho+eps;
 if(std::abs(phase-phi)+phase_error>=half)return std::nullopt;
 return RadialEvent{r,t,proof.r.lo,proof.r.hi,chart,proof.t.lo,proof.t.hi};
}
inline RadialEventPlan event_plan(const Geometry&p,const std::vector<Complex>&proposals,int max_nodes=256,double omission_budget=0){
 RadialEventPlan out;out.identity={p.X,p.Y,p.rho,p.m1,p.m2,p.a,p.bx,p.by};out.rmin=INFINITY;out.rmax=0;out.expected_images=int(proposals.size());
 std::vector<Complex> retained;
 for(auto z:proposals) {
  auto ball=image_ball(z,p);double bound=INFINITY,value=0;
  if(ball){auto range=component_magnification_bounds(*ball,p);if(range){value=(range->first+range->second)*.5;bound=std::nextafter(std::max(value-range->first,range->second-value),INFINITY);}}
  if(ball && bound<=omission_budget-out.bounded_component_error) {
   out.excluded_images.push_back({ball->z,ball->r});out.bounded_component_error=std::nextafter(out.bounded_component_error+bound,INFINITY);out.bounded_component_value+=value;out.bounded_component_error=std::nextafter(out.bounded_component_error+eps*std::abs(value),INFINITY);
  } else {retained.push_back(z);if(ball)out.component_images.push_back({ball->z,ball->r});}
 }

 struct Arc{double phi,half;int depth;};struct Branch{Arc arc;Disk ball;};std::vector<Arc>pending;std::vector<Branch>branches;
 for(int j=0;j<8;++j)pending.push_back({.137+2*pi*(j+.5)/8,pi/8,0});
 auto ball_for=[&](Arc a,Complex anchor)->std::optional<Disk>{Geometry local=p;auto target=Complex(p.X,p.Y)+std::polar(p.rho,a.phi);local.X=target.real();local.Y=target.imag();local.rho=2*p.rho*std::sin(a.half*.5)+eps*(1+std::abs(target)+p.rho);return image_ball(solve_image(anchor,target,p),local);};
 while(!pending.empty()){
  if(++out.boxes>max_nodes){out.reason="regular_arc_budget";return out;}auto a=pending.back();pending.pop_back();
  std::vector<Disk>balls;bool valid=true;
  for(auto z:retained){auto ball=ball_for(a,z);if(!ball){valid=false;break;}
   if(!out.excluded_images.empty()) {
    auto witness=branch_at(a.phi,ball->z,p);
    if(!witness || !parent_contains(*ball,*witness)){valid=false;break;}
    for(auto excluded:out.excluded_images)if(std::abs(witness->z-excluded.center)-witness->r<=excluded.radius){valid=false;break;}
    if(!valid)break;
   }
   for(auto other:balls)if(std::abs(other.z-ball->z)<=other.r+ball->r){valid=false;break;}if(!valid)break;balls.push_back(*ball);}
  if(!valid){if(a.depth>=18){out.reason="regular_initial_cover";return out;}pending.push_back({a.phi-a.half*.5,a.half*.5,a.depth+1});pending.push_back({a.phi+a.half*.5,a.half*.5,a.depth+1});continue;}
  for(auto b:balls){branches.push_back({a,b});out.rmin=std::min(out.rmin,std::abs(b.z)-b.r);out.rmax=std::max(out.rmax,std::abs(b.z)+b.r);}
 }
 while(!branches.empty()){
  if(++out.boxes>max_nodes){out.reason="regular_branch_budget";return out;}auto branch=branches.back();branches.pop_back();auto a=branch.arc;auto ball=branch.ball;bool resolved=false;
  auto f=arc_motion(ball,a.phi,a.half,p);
  if(f && std::abs(f->first.sign())==1)continue;
  if(f && std::abs(f->second.sign())==1){
   auto left=branch_at(a.phi-a.half,ball.z,p),right=branch_at(a.phi+a.half,ball.z,p);
   if(left && right && parent_contains(ball,*left) && parent_contains(ball,*right)){
    auto lo=arc_motion(*left,a.phi-a.half,0,p),hi=arc_motion(*right,a.phi+a.half,0,p);
    if(lo && hi && std::abs(lo->first.sign())==1 && std::abs(hi->first.sign())==1){
     if(lo->first.sign()==hi->first.sign())continue;
     auto event=event_from_arc(ball,a.phi,a.half,p,omission_budget*8,&out.quad_refinements);if(event){out.events.push_back(*event);resolved=true;}
    }
   }
  }
  if(resolved)continue;
  if(a.depth>=18){out.reason="regular_branch_unresolved";return out;}
  for(int side:{-1,1}) {
   Arc child{a.phi+side*a.half*.5,a.half*.5,a.depth+1};auto b=ball_for(child,ball.z);auto witness=branch_at(child.phi,ball.z,p);
   if(b && witness && parent_contains(ball,*witness) && parent_contains(*b,*witness))branches.push_back({child,*b});
   else branches.push_back({child,ball});
  }
 }
 std::sort(out.events.begin(),out.events.end(),[](auto a,auto b){return a.radius<b.radius;});out.rmin=std::max(0.,out.rmin-eps*(1+out.rmax));out.rmax+=eps*(1+out.rmax);out.completed=!out.events.empty()&&out.rmin>0;out.reason=out.completed?"regular_source_boundary":"regular_empty_events";return out;
}
}

#include "lcbinint/magnification/point_source_magnifier.hpp"
namespace lcbinint::algebraic_boundary::triple {
class PreparedRegularSupport {
    std::optional<std::array<double,5>> identity_;
    std::optional<regular_support_detail::Tree> tree_;
    magnification::PointSourceMagnifier point_;
    std::vector<Complex> image_seeds_;
    Complex seed_source_{};
    std::size_t native_solves_=0,continued_seeds_=0;
public:
    std::size_t native_seed_solves() const{return native_solves_;}
    std::size_t continued_seed_hits() const{return continued_seeds_;}
    RadialEventPlan plan(const Geometry& p,double relative_tolerance,int event_budget=256) {
        RadialEventPlan out;
        // This optimization is validated for loose relative value requests.
        // Strict references and gradients retain the full support planner.
        if(relative_tolerance<1e-4){out.reason="regular_tolerance_gate";return out;}
        if(event_budget<1){out.reason="regular_event_budget";return out;}
        p.validate();
        const auto masses=p.masses();const auto lenses=p.lenses();
        const double sum=p.m1+p.m2,bvirtual=sum-p.m1;
        const double error=(p.m1-(sum-bvirtual))+(p.m2-bvirtual);
        if(!(sum<1 || (sum==1 && error<0)) || !(masses[0]>0 && p.m1>0 && p.m2>0) ||
           p.a==0 || std::abs(lenses[2])==0 || std::abs(lenses[1]-lenses[2])==0) {
            out.reason="regular_geometry_gate";return out;
        }
        if(!angular_detail::enclosure::environment_ok()){out.reason="floating_environment";return out;}
        const std::array<double,5> identity{p.m1,p.m2,p.a,p.bx,p.by};
        if(!identity_ || *identity_!=identity){tree_.emplace(p);identity_=identity;image_seeds_.clear();}
        const int expected=tree_->count({p.X,p.Y},p.rho);
        if(expected<0){out.reason="regular_caustic_or_budget";return out;}
        std::vector<Complex> proposals;
        // Root positions are reusable proposals, not flux/support results.
        // The caustic tree independently supplies N. N disjoint point-source
        // IFT disks certify continued seeds before any boundary work starts.
        if(image_seeds_.size()==std::size_t(expected)) {
            Geometry local=p;local.rho=regular_support_detail::eps*(1+std::hypot(p.X,p.Y));
            std::vector<regular_support_detail::Disk> disks;
            bool valid=true;
            for(auto z:image_seeds_) {
                if(seed_source_!=Complex(p.X,p.Y))z=regular_support_detail::solve_image(z,{p.X,p.Y},p);
                auto disk=regular_support_detail::image_ball(z,local);
                if(!disk){valid=false;break;}
                for(auto old:disks)if(std::abs(old.z-disk->z)<=old.r+disk->r){valid=false;break;}
                if(!valid)break;
                disks.push_back(*disk);proposals.push_back(z);
            }
            if(valid)++continued_seeds_;else proposals.clear();
        }
        if(proposals.size()!=std::size_t(expected)) {
            model::TripleLensGeometry geometry;geometry.masses=masses;
            for(int j=0;j<3;++j)geometry.lens_positions[j]={lenses[j].real(),lenses[j].imag()};
            ++native_solves_;
            const auto images=point_.triple_images(geometry,{p.X,p.Y});
            if(images.size()!=std::size_t(expected)){out.reason="regular_image_count";return out;}
            for(auto image:images)proposals.push_back({image.position.x,image.position.y});
        }
        image_seeds_=proposals;seed_source_={p.X,p.Y};
        return regular_support_detail::event_plan(p,proposals,std::min(256,event_budget),relative_tolerance/8);
    }
};
}

#if defined(__GNUC__)
#pragma GCC pop_options
#endif
