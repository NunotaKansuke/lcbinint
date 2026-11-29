#include "lcbinint/magnification/algebraic_boundary/triple/regular_support.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/shape_transport.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
using namespace lcbinint::algebraic_boundary::triple;
struct Model{double radius,coordinate,amplitude;};
static bool model(const Geometry&p,bool chart,double r,double t,Model& out){
 for(int i=0;i<20;++i){auto f=event_detail::physical(r,t,p,chart);if(!f)return false;const double det=f->r*f->tt-f->t*f->rt;if(!std::isfinite(det)||det==0)return false;const double dr=(-f->v*f->tt+f->t*f->t)/det,dt=(-f->r*f->t+f->rt*f->v)/det;r+=dr;t+=dt;if(!std::isfinite(r+t)||r<=0)return false;if(std::abs(dr)+std::abs(dt)<2e-14*(1+std::abs(r)+std::abs(t)))break;}
 const auto f=event_detail::physical(r,t,p,chart);if(!f||std::abs(f->r)<1e-10||std::abs(f->tt)<1e-10)return false;const double k=-2*f->r/f->tt;if(!std::isfinite(k)||k==0)return false;out={r,t,4*std::sqrt(std::abs(k))/(1+t*t)};return true;
}
static Geometry shifted(Geometry p,int j,double d){switch(j){case 0:p.X+=d;break;case 1:p.Y+=d;break;case 2:p.rho+=d;break;case 3:p.m1+=d;break;case 4:p.m2+=d;break;case 5:p.a+=d;break;case 6:p.bx+=d;break;default:p.by+=d;}return p;}
int main(){std::cout<<std::setprecision(17)<<"case,event,side,delta,param,width,lead,dwidth,dlead,rem,ref\n";int cases=0;
 for(int fixture=0;fixture<2;++fixture){Geometry p=fixture==0?Geometry{.1,.15,.15,.2,.08,1.,-.4,.6}:Geometry{.1258549239677236,.06379371886791989,.3,.2,.08,1.,-.4,.6};PreparedRegularSupport support;auto plan=support.plan(p,1e-4,200000,false);if(!plan.completed)return 2;int ie=0;
 for(auto event:plan.events){if(!refine_event_center(event,p,true)){++ie;continue;}Model base;if(!model(p,event.reciprocal,event.radius,event.coordinate,base)){++ie;continue;}const auto f=event_detail::physical(base.radius,base.coordinate,p,event.reciprocal);const double side=(-2*f->r/f->tt)>0?1:-1;std::array<double,8> dr{},da{};bool derivative=true;
 for(int j=0;j<8;++j){double h=1e-5;Model a,b,c,d;derivative&=model(shifted(p,j,h),event.reciprocal,base.radius,base.coordinate,a)&&model(shifted(p,j,-h),event.reciprocal,base.radius,base.coordinate,b)&&model(shifted(p,j,h/2),event.reciprocal,base.radius,base.coordinate,c)&&model(shifted(p,j,-h/2),event.reciprocal,base.radius,base.coordinate,d);if(!derivative)break;const double r1=(a.radius-b.radius)/(2*h),r2=(c.radius-d.radius)/h,a1=(a.amplitude-b.amplitude)/(2*h),a2=(c.amplitude-d.amplitude)/h;if(std::abs(r1-r2)>1e-5*(1+std::abs(r2))||std::abs(a1-a2)>1e-5*(1+std::abs(a2))){derivative=false;break;}dr[j]=r2;da[j]=a2;}
 if(!derivative){++ie;continue;}const double theta=(event.reciprocal?std::acos(-1.):0)+2*std::atan(base.coordinate);int accepted=0;
 for(double delta:{1e-3,3e-4,1e-4,3e-5,1e-5,3e-6,1e-6}){const double R=base.radius+side*delta;if(!(R>0))continue;auto top=angular_topology(R,p);if(!top.completed||top.roots.size()<2)continue;struct E{double theta,motion[8];};std::vector<E> endpoints;shape_gradient_detail::Ray ray(p,R);ShapeGradientResult work;for(auto root:top.roots){double x=(root.lo+root.hi)*.5;shape_gradient_detail::Endpoint q;if(!shape_gradient_detail::endpoint_impl(ray,R,p,x,2*std::acos(-1.),q,work))continue;E e{};e.theta=theta+std::remainder(q.theta-theta,2*std::acos(-1.));for(int j=0;j<8;++j)e.motion[j]=q.motion[j];endpoints.push_back(e);}std::sort(endpoints.begin(),endpoints.end(),[&](const E&a,const E&b){return std::abs(a.theta-theta)<std::abs(b.theta-theta);});if(endpoints.size()<2)continue;auto l=endpoints[0],h=endpoints[1];if(l.theta>h.theta)std::swap(l,h);if(!(l.theta<theta&&h.theta>theta))continue;const double width=h.theta-l.theta,lead=base.amplitude*std::sqrt(delta);if(!(width<2*lead&&width>.5*lead))continue;++accepted;for(int j=0;j<8;++j){double dw=h.motion[j]-l.motion[j],dl=da[j]*std::sqrt(delta)-base.amplitude*side*dr[j]/(2*std::sqrt(delta));std::cout<<fixture<<','<<ie<<','<<side<<','<<delta<<','<<j<<','<<width<<','<<lead<<','<<dw<<','<<dl<<','<<(dw-dl)<<','<<dr[j]<<'\n';}}
 if(accepted>=4)++cases;++ie;
 }}std::cerr<<"fold_events "<<cases<<'\n';return cases?0:1;}
