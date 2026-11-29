from pathlib import Path
p=Path('src/lcbinint/magnification/algebraic_boundary/triple/angular_sector_certificate.hpp');s=p.read_text().replace('#include "angular_topology.hpp"','#include "angular_topology.hpp"\n#include "radial_events.hpp"')
pos=s.rfind('\n}')
s=s[:pos]+'''
// At a known simple fold F=F_t=0. For a ray anchored to the event box,
// |F(Re,t(Re))| <= .5 max|F_tt| delta_t^2. A one-sided interval bound on
// F_R+sF_t then certifies the sign up to the first representable interior
// sample, without subtracting an uncertain polynomial constant near zero.
inline bool fold_ray_collar(const Geometry& p,const MovingRay& ray,const RadialEvent& event,double outer,bool left,bool positive,double safe){
 using I=interval_detail::Interval<double>;if(event.reciprocal!=ray.reciprocal)return false;
 const double ra=left?event.radius_lo:outer,rb=left?outer:event.radius_hi;if(!(rb>ra))return false;
 const I t=I(ray.coordinate)+I(ray.slope)*(I(ra,rb)-I(ray.radius));
 const I coords(std::min(t.lo,event.coordinate_lo),std::max(t.hi,event.coordinate_hi));const auto f=physical_detail::physical(I(ra,rb),coords,p,ray.reciprocal);if(!f)return false;
 const I derivative=f->r+f->t*I(ray.slope);const int wanted=(positive?1:-1)*(left?1:-1);if(derivative.sign()!=wanted)return false;
 const double d=std::min(std::abs(derivative.lo),std::abs(derivative.hi));
 const I delta=I(ray.coordinate)+I(ray.slope)*(I(event.radius_lo,event.radius_hi)-I(ray.radius))-I(event.coordinate_lo,event.coordinate_hi);
 const double delta_max=std::max(std::abs(delta.lo),std::abs(delta.hi)),curvature=std::max(std::abs(f->tt.lo),std::abs(f->tt.hi));
 const double sample=std::nextafter(safe,outer);const I distance=left?I(sample)-I(event.radius_hi):I(event.radius_lo)-I(sample);if(!(distance.lo>0))return false;
 const I residue=I(.5)*I(curvature)*I(delta_max)*I(delta_max),margin=I(d)*distance;return residue.hi<margin.lo;
}
inline bool moving_ray_sign_with_folds(const Geometry& p,const point_polynomial_detail::Cache<double>& tape,double a,double b,double safe_a,double safe_b,const MovingRay& ray,bool positive,const std::vector<RadialEvent>& events){
 if(moving_ray_sign(tape,a,b,ray,positive))return true;double lo=a,hi=b;bool trimmed=false;
 for(const auto& e:events){if(e.radius!=a&&e.radius!=b)continue;const bool left=e.radius==a;const double outer=left?a+(b-a)/16:b-(b-a)/16;
  if(fold_ray_collar(p,ray,e,outer,left,positive,left?safe_a:safe_b)){if(left)lo=outer;else hi=outer;trimmed=true;}}
 return trimmed&&moving_ray_sign(tape,lo,hi,ray,positive);
}
template<class Anchor> std::optional<std::vector<MovingRay>> certify_following_folds(const Geometry& p,const AngularTopology& topology,const Anchor& anchor,double a,double b,double safe_a,double safe_b,const point_polynomial_detail::Cache<double>& tape,bool positive,const std::vector<RadialEvent>& events){
 const int n=int(anchor.count);if(n<2||n>3||topology.roots.size()!=std::size_t(2*n))return std::nullopt;const double period=2*std::acos(-1.),mid=.5*(a+b);struct Arc{double mid,half,dl,dh;};std::vector<Arc> arcs;for(int j=0;j<n;++j){const auto& q=anchor.arcs[j];double center=.5*(q.lo+q.hi);center-=period*std::floor(center/period);arcs.push_back({center,.5*(q.hi-q.lo),q.dlo,q.dhi});}std::sort(arcs.begin(),arcs.end(),[](const auto& x,const auto& y){return x.mid<y.mid;});std::vector<MovingRay> result;
 for(int j=0;j<n;++j){const auto& x=arcs[j];const auto& y=arcs[(j+1)%n];const double component_lo=positive?x.mid-x.half:x.mid+x.half,component_hi=positive?x.mid+x.half:y.mid-y.half+(j+1==n?period:0),angle=.5*(component_lo+component_hi),radial=positive?.5*(x.dl+x.dh):.5*(x.dh+y.dl);
  std::vector<MovingRay> candidates;double t=std::tan(angle*.5);bool chart=std::abs(t)>1;if(chart)t=-1/t;candidates.push_back({mid,t,0,angle,chart});candidates.push_back({mid,t,.5*(1+t*t)*radial,angle,chart});
  for(const auto& e:events){if(e.radius!=a&&e.radius!=b)continue;const double base=e.reciprocal?std::acos(-1.):0;const double target=std::tan((angle-base)*.5),slope=(target-e.coordinate)/(mid-e.radius);if(!std::isfinite(slope))continue;candidates.push_back({e.radius,e.coordinate,slope,angle,e.reciprocal});
   for(const auto& other:events){if(other.radius==e.radius||(other.radius!=a&&other.radius!=b)||other.reciprocal!=e.reciprocal)continue;const double s=(other.coordinate-e.coordinate)/(other.radius-e.radius);candidates.push_back({e.radius,e.coordinate,s,angle,e.reciprocal});}}
  bool found=false;for(auto ray:candidates){auto u=ray.unit(mid);double actual=std::arg(u);actual=angle+std::remainder(actual-angle,period);if(!(actual>component_lo+1e-12&&actual<component_hi-1e-12))continue;
   if(!moving_ray_sign_with_folds(p,tape,a,b,safe_a,safe_b,ray,positive,events))continue;ray.angle=actual-period*std::floor(actual/period);result.push_back(ray);found=true;break;}
  if(!found)return std::nullopt;
 }
 std::sort(result.begin(),result.end(),[](const auto& x,const auto& y){return x.angle<y.angle;});return result;
}
'''+s[pos:];p.write_text(s)
