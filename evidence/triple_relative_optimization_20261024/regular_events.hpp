#pragma once
#include "regular_cache.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/radial_events.hpp"
namespace regular_cache_probe {
using I=angular_detail::I<double>;template<class T>using C=coefficient_detail::C<T>;
template<class T> std::optional<std::pair<T,T>> motion(C<T> z,T phase_re,T phase_im,const Geometry&p){
 auto lenses=p.lenses();std::array<T,3> masses{T(1)-T(p.m1)-T(p.m2),T(p.m1),T(p.m2)};C<T> shear{},third{};
 for(int j=0;j<3;++j){const C<T> d=coefficient_detail::conj(z-C<T>{T(lenses[j].real()),T(lenses[j].imag())});const T norm=d.re*d.re+d.im*d.im;if(!physical_detail::positive_value(norm))return std::nullopt;C<T> v=coefficient_detail::conj(d)*C<T>{physical_detail::reciprocal_value(norm)};shear=shear+C<T>{T(masses[j])}*v*v;third=third+C<T>{T(masses[j])}*v*v*v;}
 const T det=T(1)-shear.re*shear.re-shear.im*shear.im;
 if constexpr(std::is_same_v<T,I>){if(!det.valid() || det.sign()==2 || det.sign()==0)return std::nullopt;}
 else if(det==0)return std::nullopt;
 T inverse;
 if constexpr(std::is_same_v<T,I>){inverse={interval_detail::down(1/det.hi),interval_detail::up(1/det.lo)};}
 else inverse=1/det;
 auto inv=[&](C<T> v){return (v-shear*coefficient_detail::conj(v))*C<T>{inverse};};
 const C<T> phase{phase_re,phase_im};const C<T> zp=inv(C<T>{-T(p.rho)*phase_im,T(p.rho)*phase_re});
 const C<T> conjugate=coefficient_detail::conj(zp);const C<T> zpp=inv(phase*C<T>{-T(p.rho)}+C<T>{T(2)}*third*conjugate*conjugate);
 return std::make_pair((coefficient_detail::conj(z)*zp).re,(coefficient_detail::conj(zp)*zp+coefficient_detail::conj(z)*zpp).re);
}
inline Complex solve_image(Complex z,Complex target,const Geometry&p){auto l=p.lenses();auto m=p.masses();for(int i=0;i<20;++i){Complex f=z-target,shear{};for(int j=0;j<3;++j){auto v=1./std::conj(z-l[j]);f-=m[j]*v;shear+=m[j]*v*v;}double det=1-std::norm(shear);if(det==0)break;auto step=(f-shear*std::conj(f))/det;if(!std::isfinite(std::abs(step)))break;if(std::abs(step)>.1)step*=.1/std::abs(step);z-=step;if(std::abs(step)<2e-15*(1+std::abs(z)))break;}return z;}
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
 for(int j=0;j<3;++j){double distance=std::abs(z-l[j]),lower=distance-r;if(!(lower>0))return std::nullopt;auto v=1./std::conj(z-l[j]);k+=m[j]*v*v;dk+=2*(m[j]+dm)*r/(lower*lower*lower);kc+=(m[j]+.01)/(lower*lower);if(j){auto weight=m[j]*std::conj(l[j]);U+=weight*v*v;third+=weight*v*v*v;dU+=2*m[j]*std::abs(l[j])*r/(lower*lower*lower);dT+=3*m[j]*std::abs(l[j])*r/(lower*lower*lower*lower);uc+=m[j]*std::abs(l[j])/(lower*lower);tc+=m[j]*std::abs(l[j])/(lower*lower*lower);}}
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
inline std::optional<RadialEvent> event_from_arc(const Disk&parent,double phi,double half,const Geometry&p,double relative_tolerance=0){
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
 if(proof.kind!=2){proof=event_detail::prove_quad(box,p);if(proof.kind!=2)return std::nullopt;}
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
 RadialEventPlan out;out.identity={p.X,p.Y,p.rho,p.m1,p.m2,p.a,p.bx,p.by};out.rmin=INFINITY;out.rmax=0;
 std::vector<Complex> retained;
 for(auto z:proposals) {
  auto ball=image_ball(z,p);double bound=INFINITY,value=0;
  if(ball){auto range=component_magnification_bounds(*ball,p);if(range){value=(range->first+range->second)*.5;bound=std::nextafter(std::max(value-range->first,range->second-value),INFINITY);}}
  if(ball && bound<=omission_budget-out.bounded_component_error) {
   out.excluded_images.push_back({ball->z,ball->r});out.bounded_component_error=std::nextafter(out.bounded_component_error+bound,INFINITY);out.bounded_component_value+=value;
  } else retained.push_back(z);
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
     auto event=event_from_arc(ball,a.phi,a.half,p,omission_budget*8);if(event){out.events.push_back(*event);resolved=true;}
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
