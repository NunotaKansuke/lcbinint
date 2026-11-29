#pragma once
#include "shape_transport.hpp"
#include "patterson_rule.hpp"
#include "radial_coefficient_frame.hpp"
#include "fused_integrator.hpp"
#include <map>
namespace lcbinint::algebraic_boundary::triple {
struct PattersonTuning {double angular_scale=1;int minimum_radial=3,critical_order=8;double selected_lo=-INFINITY,selected_hi=INFINITY,chart_width=0;};
#ifdef LCBININT_TRIPLE_DIAGNOSTIC_TUNING
inline thread_local PattersonTuning patterson_tuning;
struct PattersonRecord {double lo,hi,radial_error,inner_error;int level;std::size_t points;RadiusIntegral<true> value;std::vector<std::array<double,5>> cells;};
inline thread_local std::vector<PattersonRecord> patterson_records;
inline PattersonTuning active_patterson_tuning(){return patterson_tuning;}
#else
inline PattersonTuning active_patterson_tuning(){return {};}
#endif
// A gradient-owned stream: no completed scalar integral or tangent replay.
// The proved band supplies the root count. Successful angular endpoints and
// complete value/tangent packets are retained as the radial rule grows.
template<bool Gradient> class PattersonPanel {
 static_assert(Gradient,"stream panel is a gradient-specific implementation");
 using Packet=shape_gradient_detail::RadiusResult;
 using Anchor=shape_gradient_detail::RadiusAnchor;
 struct Point {Packet value;Anchor anchor;AngularTopology topology;double angular_error=0;bool value_ready=false;std::unique_ptr<shape_gradient_detail::GeometryCores> cores;};
 struct Context {std::map<double,Point> points;std::unique_ptr<root_pair_detail::RadialCache<8>> pairs;ShapeGradientResult work;std::shared_ptr<root_pair_detail::PreparedFrames> frames;};
 std::shared_ptr<Context> context_=std::make_shared<Context>();bool owns_context_=true;
 Geometry p_;FoldRadialMap map_;AngularOptions options_;std::shared_ptr<SharedRadiusCache<Gradient>> shared_;
 double relative_,absolute_,uniform_weight_=1,limb_weight_=0,origin_=0,safe_lo_=0,safe_hi_=0;
 bool uniform_,weighted_,moving_=false,charts_checked_=false;
 mutable bool trace_active_=true;
 std::array<double,8> base_{},slope_{},zero_errors_{};
 std::optional<AngularTopology> band_;std::vector<RadialEvent> events_;
 struct FoldHint {double radius,theta,square_slope;};std::vector<FoldHint> hints_;
 RadiusIntegral<true> accepted_;int level_=0,angular_level_=0;double radial_error_=INFINITY,inner_error_=0;
 // Hermite interpolation is only a root predictor. Every predicted endpoint
 // still passes physical Newton, orientation, membership and disjointness.
 struct Curve {int n=0,count=0;std::array<double,7> x{},w{},d{};std::array<std::array<std::array<double,4>,3>,7> data{};};
 struct Cell {int kind=0;FoldRadialMap coordinates;double center=0,scale=1;std::shared_ptr<Curve> curve;};
 std::vector<Cell> cells_;
 std::vector<std::array<double,2>> previous_cells_;
 std::array<double,2> mapped(const Cell& cell,double x)const{
  const auto t=cell.coordinates(x);if(!cell.kind)return t;
  if(cell.kind==1)return {cell.center+cell.scale*std::sinh(t[0]),cell.scale*std::cosh(t[0])*t[1]};
  const double sh=std::sinh(t[0]*.5),d=2*cell.scale*sh*sh;
  return {cell.kind==2?cell.center+d:cell.center-d,cell.scale*std::sinh(t[0])*t[1]};
 }
 struct RuleView {const std::vector<double>& x;const std::vector<double>& w;const std::vector<double>& interp;};
 static RuleView integration_rule(int level,bool weighted,bool limb=false){
  if(weighted){const auto& q=limb?linear_radial_rule(level):radial_rule(level,true);return {q.x,q.w,q.interp};}
  const auto& q=patterson_rule(level);return {q.x,q.w,q.interp};
 }
 bool build_curve(Cell& cell,int level){
  const auto rule=integration_rule(level,weighted_&&cell.kind==0);if(rule.x.size()>7)return false;
  auto curve=std::make_shared<Curve>();curve->n=int(rule.x.size());
  for(int k=0;k<curve->n;++k){const auto node=mapped(cell,rule.x[k]);auto it=context_->points.find(node[0]);if(it==context_->points.end()||it->second.anchor.radius!=node[0])return false;const auto& anchor=it->second.anchor;
   if(!anchor.count||anchor.count>3||(k&&int(anchor.count)!=curve->count))return false;curve->count=int(anchor.count);curve->x[k]=rule.x[k];
   std::array<bool,3> used{};
   for(int a=0;a<curve->count;++a){int selected=a;double shift=0;
    if(k){double best=INFINITY;for(int b=0;b<curve->count;++b)if(!used[b]){const auto& arc=anchor.arcs[b];const double mean=.5*(arc.lo+arc.hi),ref=curve->data[k-1][a][0],delta=std::remainder(mean-ref,2*std::acos(-1.));if(std::abs(delta)<best){best=std::abs(delta);selected=b;shift=ref+delta-mean;}}}
    used[selected]=true;const auto& arc=anchor.arcs[selected];const double jac=(cell.kind==3?-1:1)*node[1];
    curve->data[k][a]={.5*(arc.lo+arc.hi)+shift,.5*(arc.hi-arc.lo),.5*jac*(arc.dlo+arc.dhi),.5*jac*(arc.dhi-arc.dlo)};
   }
  }
  double largest=0;for(int j=0;j<curve->n;++j){double w=1,d=0;for(int k=0;k<curve->n;++k)if(k!=j){const double dx=curve->x[j]-curve->x[k];w/=dx;d+=1/dx;}curve->w[j]=w;curve->d[j]=d;largest=std::max(largest,std::abs(w));}for(int j=0;j<curve->n;++j)curve->w[j]/=largest;
  cell.curve=std::move(curve);return true;
 }
 bool predict(const Cell& cell,double x,AngularTopology& result)const{
  if(!cell.curve||!band_)return false;const auto& c=*cell.curve;std::array<double,7> l{};double sum=0;
  for(int k=0;k<c.n;++k){const double dx=x-c.x[k];if(std::abs(dx)<8*std::numeric_limits<double>::epsilon())return false;l[k]=c.w[k]/dx;sum+=l[k];}if(!std::isfinite(sum)||sum==0)return false;
  result=*band_;result.arcs.resize(c.count);
  for(int a=0;a<c.count;++a){double mean=0,half=0;for(int k=0;k<c.n;++k){const double dx=x-c.x[k],lk=l[k]/sum,h=(1-2*dx*c.d[k])*lk*lk,q=dx*lk*lk;mean+=h*c.data[k][a][0]+q*c.data[k][a][2];half+=h*c.data[k][a][1]+q*c.data[k][a][3];}if(!(half>0&&std::isfinite(mean)&&std::isfinite(half)))return false;result.arcs[a]={mean-half,mean+half};}return true;
 }
 bool proposal(double R,AngularTopology& topology,double& seed_radius,Anchor& anchor){
  seed_radius=R;anchor={};
  const auto exact=context_->points.find(R);if(exact!=context_->points.end()){topology=exact->second.topology;anchor=exact->second.anchor;return true;}
  auto it=context_->points.lower_bound(R);
  if(it!=context_->points.end() || it!=context_->points.begin()){
   auto seed=it;if(seed==context_->points.end() || (seed!=context_->points.begin()&&std::abs(std::prev(seed)->first-R)<std::abs(seed->first-R)))--seed;
   topology=seed->second.topology;seed_radius=seed->first;anchor=seed->second.anchor;
  }else if(band_){topology=*band_;seed_radius=map_.a+(map_.b-map_.a)*.5;}
  else {topology=angular_topology(R,p_,options_,shared_?shared_->coefficients.get():nullptr);++context_->work.global_radii;}
  if(!topology.completed){reason="stream_topology_missing";return false;}

  if(anchor.count&&seed_radius!=R){
   struct Root {std::size_t arc;bool high;double theta,radial;};std::vector<Root> roots;
   for(std::size_t i=0;i<anchor.count;++i){const auto& a=anchor.arcs[i];roots.push_back({i,false,a.lo,a.dlo});roots.push_back({i,true,a.hi,a.dhi});const double width=a.hi-a.lo,dl=a.dlo*(R-seed_radius),dh=a.dhi*(R-seed_radius);if(std::abs(dl)<width*.25)topology.arcs[i].lo+=dl;if(std::abs(dh)<width*.25)topology.arcs[i].hi+=dh;}
   auto ordered_hints=hints_;std::sort(ordered_hints.begin(),ordered_hints.end(),[&](auto a,auto b){return std::abs(R-a.radius)<std::abs(R-b.radius);});
   for(const auto& hint:ordered_hints){const double old=seed_radius-hint.radius,distance=R-hint.radius;if(!(old*distance>0&&std::abs(distance)<16*std::abs(old)&&hint.square_slope*old>0))continue;
    auto ranked=roots;for(auto& root:ranked)root.theta=hint.theta+std::remainder(root.theta-hint.theta,2*std::acos(-1.));std::sort(ranked.begin(),ranked.end(),[&](auto a,auto b){return std::abs(a.theta-hint.theta)<std::abs(b.theta-hint.theta);});if(ranked.size()<2)continue;
    const double reach=2*std::sqrt(hint.square_slope*old),far=std::max(std::abs(ranked[0].theta-hint.theta),std::abs(ranked[1].theta-hint.theta));if(far>reach||(ranked.size()>2&&std::abs(ranked[2].theta-hint.theta)<1.5*far))continue;
    auto a=ranked[0],b=ranked[1];if(a.theta>b.theta)std::swap(a,b);const double mean=(a.theta+b.theta)*.5+.5*(a.radial+b.radial)*(R-seed_radius),half=(b.theta-a.theta)*.5*std::sqrt(distance/old);
    for(auto proposal:std::array<std::pair<Root,double>,2>{{{a,mean-half},{b,mean+half}}}){auto& angle=proposal.first.high?topology.arcs[proposal.first.arc].hi:topology.arcs[proposal.first.arc].lo;angle+=std::remainder(proposal.second-angle,2*std::acos(-1.));}break;
   }
   // All guesses now belong to the requested radius. The physical Newton,
   // orientation and disjointness checks still decide local acceptance.
   seed_radius=R;anchor={};
  }

  return true;
 }
 bool point(double R,Point*& output,const AngularTopology* predicted=nullptr){
  if(R<=safe_lo_)R=std::nextafter(safe_lo_,map_.b);if(R>=safe_hi_)R=std::nextafter(safe_hi_,map_.a);
  auto found=context_->points.find(R);if(found!=context_->points.end()&&found->second.value_ready){output=&found->second;return true;}
  AngularTopology topology;double seed_radius=R;Anchor anchor;if(predicted&&found==context_->points.end())topology=*predicted;else if(!proposal(R,topology,seed_radius,anchor))return false;

  std::array<double,8> motion;for(int j=0;j<8;++j)motion[j]=base_[j]+slope_[j]*(R-origin_);
  Point value;const double gate=std::max(1e-12,relative_*.1*active_patterson_tuning().angular_scale);
  std::vector<shape_gradient_detail::TransportedArc> transported;
#ifdef LCBININT_TRIPLE_PREPARED_PAIR
  transported.resize(topology.arcs.size());
  if(!topology.roots.empty())for(std::size_t i=0;i<topology.arcs.size();++i){const auto& arc=topology.arcs[i];auto& packet=transported[i];auto frame=context_->frames->get(p_,(arc.lo+arc.hi)*.5,R);
   if(!frame->prepare(R,motion,arc.lo,arc.hi,packet.model,packet.lr,packet.hr))continue;
   const auto& model=packet.model;const auto& pair=model.pair;const double m=pair.mean.value,v=pair.square.value,h=model.half_width;std::array<double,7> pc{};double bound=0,power=1,derivative_bound=0;
   for(int k=0;k<7;++k){pc[k]=model.polynomial[k].value;bound+=std::abs(pc[k])*power;if(k)derivative_bound+=k*std::abs(pc[k])*std::pow(std::abs(m)+h,k-1);power*=std::abs(m)+h;}
   const auto equations=root_pair_detail::equations(pc,m,v);const double det=std::abs(equations.em*equations.ov-equations.ev*equations.om),eps=std::numeric_limits<double>::epsilon();
   const double em=64*eps*(std::abs(equations.ev)*derivative_bound+std::abs(equations.ov)*bound)/det,ev=64*eps*(std::abs(equations.om)*bound+std::abs(equations.em)*derivative_bound)/det;
   if(!(ev<1e-7*v&&std::isfinite(em)))continue;
   const double l=m-h,r=m+h;const auto quotient=[&](double t){double q=pair.quotient[4].value;for(int k=3;k>=0;--k)q=q*t+pair.quotient[k].value;return q;};
   if(!(quotient(l)<0&&quotient(r)<0))continue;
   bool poles=true;for(const auto& pole:model.poles)for(double t:{l,r})if(!(((pole[2].value*t+pole[1].value)*t+pole[0].value)>1e-14*(1+R*R)))poles=false;if(!poles)continue;
   if(!frame->verified){shape_gradient_detail::Ray ray(p_,R);double error=0;const double theta=model.center+2*std::atan(m);const auto q=ray.sample<false>(theta,error),jl=ray.sample(model.center+2*std::atan(l),error),jr=ray.sample(model.center+2*std::atan(r),error);bool okay=jl.dtheta>0&&jr.dtheta<0&&q.phi>0;
    const double predicted=model.phi_from_factor(m,-v);okay=okay&&std::abs(predicted-q.phi)+error<1e-7*q.phi;
    for(int j=0;j<8;++j){const double dl=2*(pair.mean.dp[j]-.5*pair.square.dp[j]/h)/(1+l*l),dr=2*(pair.mean.dp[j]+.5*pair.square.dp[j]/h)/(1+r*r),fl=-(jl.dp[j]+jl.dR*motion[j])/jl.dtheta,fr=-(jr.dp[j]+jr.dR*motion[j])/jr.dtheta;okay=okay&&std::abs(dl-fl)<1e-7*(1+std::abs(fl))&&std::abs(dr-fr)<1e-7*(1+std::abs(fr));}
    if(!okay)continue;frame->verified=true;
   }
   packet.error=2*(2*em+ev/h);packet.ready=true;
  }
#endif
  bool completed=shape_gradient_detail::radius(R,p_,topology,!uniform_,4,motion,value.value,context_->work,seed_radius,&anchor,&context_->pairs,gate,&value.angular_error,true,transported.empty()?nullptr:&transported,active_patterson_tuning().critical_order,found!=context_->points.end()?found->second.cores.get():nullptr);
  if(!completed){
   LCBININT_COUPLED_SCOPE(topology);
   auto proposals=topology;proposals.roots.clear();for(const auto& arc:topology.arcs){for(double angle:{arc.lo,arc.hi}){while(angle<-std::acos(-1.)*.5)angle+=2*std::acos(-1.);while(angle>std::acos(-1.)*1.5)angle-=2*std::acos(-1.);proposals.roots.push_back({angle,angle});}}std::sort(proposals.roots.begin(),proposals.roots.end(),[](auto a,auto b){return a.lo<b.lo;});
   auto repaired=continued_topology(R,p_,proposals,options_,int(topology.roots.size()),shared_?shared_->coefficients.get():nullptr);
   if(!repaired.completed){repaired=angular_topology(R,p_,options_,shared_?shared_->coefficients.get():nullptr);++context_->work.global_radii;}else ++context_->work.continued_radii;
   value={};anchor={};if(!repaired.completed || !shape_gradient_detail::radius(R,p_,repaired,!uniform_,4,motion,value.value,context_->work,R,&anchor,&context_->pairs,gate,&value.angular_error,true,nullptr,active_patterson_tuning().critical_order)){reason="stream_local_repair";return false;}
   topology=std::move(repaired);
  }
  // The same proved root count, with its continued endpoint coordinates.
  value.topology=std::move(topology);value.anchor=anchor;
  for(std::size_t i=0;i<anchor.count;++i)value.topology.arcs[i]={anchor.arcs[i].lo,anchor.arcs[i].hi};
  value.value_ready=true;if(found!=context_->points.end()){found->second=std::move(value);output=&found->second;}else output=&context_->points.emplace(R,std::move(value)).first->second;return true;
 }
 bool geometry_point(double R,Point*& output){
  if(R<=safe_lo_)R=std::nextafter(safe_lo_,map_.b);if(R>=safe_hi_)R=std::nextafter(safe_hi_,map_.a);auto found=context_->points.find(R);if(found!=context_->points.end()){output=&found->second;return true;}
  AngularTopology topology;Anchor anchor;double seed_radius=R;if(!proposal(R,topology,seed_radius,anchor))return false;
  Point value;value.cores=std::make_unique<shape_gradient_detail::GeometryCores>();const auto resolve=[&](AngularTopology& t){shape_gradient_detail::Ray ray(p_,R);value.anchor={};value.anchor.radius=R;
   if(t.arcs.size()>3)return false;
   for(std::size_t i=0;i<t.arcs.size();++i){const auto arc=t.arcs[i];shape_gradient_detail::Endpoint lo,hi;lo.theta=arc.lo;hi.theta=arc.hi;
    if(!t.roots.empty()){const double width=arc.hi-arc.lo;if(!shape_gradient_detail::spatial_endpoint(ray,R,p_,arc.lo,width,lo,context_->work,&(*value.cores)[i][0])||!shape_gradient_detail::spatial_endpoint(ray,R,p_,arc.hi,width,hi,context_->work,&(*value.cores)[i][1])||!(lo.slope>0&&hi.slope<0&&hi.theta>lo.theta))return false;
     for(std::size_t j=0;j<i;++j)for(int turn:{-1,0,1}){const auto& previous=value.anchor.arcs[j];const double shift=turn*2*std::acos(-1.);if(std::max(lo.theta,previous.lo+shift)<std::min(hi.theta,previous.hi+shift))return false;}
     double error=0;if(!(ray.sample<false>((lo.theta+hi.theta)*.5,error).phi>0))return false;
    }
    value.anchor.arcs[value.anchor.count++]={lo.theta,hi.theta,lo.radial_motion,hi.radial_motion,lo.precise_theta,hi.precise_theta,lo.wide,hi.wide};t.arcs[i]={lo.theta,hi.theta};
   }return true;
  };
  if(!resolve(topology)){LCBININT_COUPLED_SCOPE(topology);auto proposals=topology;proposals.roots.clear();for(const auto& arc:topology.arcs)for(double angle:{arc.lo,arc.hi}){while(angle<-std::acos(-1.)*.5)angle+=2*std::acos(-1.);while(angle>std::acos(-1.)*1.5)angle-=2*std::acos(-1.);proposals.roots.push_back({angle,angle});}std::sort(proposals.roots.begin(),proposals.roots.end(),[](auto a,auto b){return a.lo<b.lo;});auto repaired=continued_topology(R,p_,proposals,options_,int(topology.roots.size()),shared_?shared_->coefficients.get():nullptr);
   if(!repaired.completed){repaired=angular_topology(R,p_,options_,shared_?shared_->coefficients.get():nullptr);++context_->work.global_radii;}else ++context_->work.continued_radii;
   if(!repaired.completed||!resolve(repaired)){reason="patterson_geometry_repair";return false;}topology=std::move(repaired);
  }
  value.topology=std::move(topology);output=&context_->points.emplace(R,std::move(value)).first->second;return true;
 }

 void real_cells(){
  // A real neighbouring fold also limits the analytic disk of a nominally
  // isolated component. Keep the incumbent hyperbolic pair chart when that
  // disk is close; a two-event count alone does not certify a smooth weight.
  if(weighted_){const double width=map_.b-map_.a,match=64*std::numeric_limits<double>::epsilon()*(1+map_.b);for(const auto& e:events_)if((e.radius<map_.a-match&&map_.a-e.radius<4*width)||(e.radius>map_.b+match&&e.radius-map_.b<4*width)){weighted_=false;break;}}
  if(weighted_){cells_.push_back({0,{map_.a,map_.b,false,false},0,1});return;}
  const double width=map_.b-map_.a,match=64*std::numeric_limits<double>::epsilon()*(1+map_.b);
  double ls=INFINITY,rs=INFINITY;bool left=false,right=false;
  for(const auto& e:events_){if(e.radius<map_.a-match)ls=std::min(ls,(map_.a-e.radius)*.5);if(e.radius>map_.b+match)rs=std::min(rs,(e.radius-map_.b)*.5);left|=std::abs(e.radius-map_.a)<match;right|=std::abs(e.radius-map_.b)<match;}
  // Real neighbouring events form the two factors of the same exterior
  // fold chart. Do not discard a moderate gap by a fixed width ratio: its
  // scalar flux can look converged while material transport stays sharp.
  left&=std::isfinite(ls);right&=std::isfinite(rs);
  auto add=[&](double a,double b,bool at_left,double scale,bool fold){const double limit=2*std::asinh(std::sqrt((b-a)/(2*scale)));const int n=std::max(1,int(std::ceil(limit/(active_patterson_tuning().chart_width>0?active_patterson_tuning().chart_width:(uniform_?3.:2.)))));for(int i=0;i<n;++i)cells_.push_back({at_left?2:3,{limit*i/n,limit*(i+1)/n,false,fold&&i+1==n},at_left?a:b,scale});};
  if(left&&right){double mid=map_.a+width*.5;add(map_.a,mid,true,ls,false);add(mid,map_.b,false,rs,false);}
  else if(left)add(map_.a,map_.b,true,ls,map_.right);
  else if(right)add(map_.a,map_.b,false,rs,map_.left);
  else cells_.push_back({0,weighted_?FoldRadialMap{map_.a,map_.b,false,false}:map_,0,1});
 }
 bool complex_cells(){
  if(charts_checked_)return false;LCBININT_COUPLED_SCOPE(chart);charts_checked_=true;
  std::vector<shape_gradient_detail::RadialComplexPair> pairs;
  for(const auto& entry:context_->points){if(entry.first<=map_.a||entry.first>=map_.b)continue;
   for(std::size_t i=0;i<entry.second.anchor.count;++i)for(double theta:{entry.second.anchor.arcs[i].lo,entry.second.anchor.arcs[i].hi}){
    auto pair=shape_gradient_detail::radial_complex_pair(entry.first,theta,map_.a,map_.b,p_);if(!pair)continue;bool known=false;
    for(const auto& old:pairs)if(std::abs(old.center-pair->center)<1e-6*(map_.b-map_.a))known=true;if(!known)pairs.push_back(*pair);
   }
  }
  if(pairs.empty())return false;std::sort(pairs.begin(),pairs.end(),[](auto a,auto b){return a.center<b.center;});cells_.clear();weighted_=false;
  for(std::size_t i=0;i<pairs.size();++i){const auto p=pairs[i];const double a=i?(pairs[i-1].center+p.center)*.5:map_.a,b=i+1<pairs.size()?(p.center+pairs[i+1].center)*.5:map_.b;
   const double lo=std::asinh((a-p.center)/p.scale),hi=std::asinh((b-p.center)/p.scale);const int n=std::max(1,int(std::ceil((hi-lo)/(active_patterson_tuning().chart_width>0?active_patterson_tuning().chart_width:(uniform_?3.:2.)))));
   for(int k=0;k<n;++k)cells_.push_back({1,{lo+(hi-lo)*k/n,lo+(hi-lo)*(k+1)/n,i==0&&k==0&&map_.left,i+1==pairs.size()&&k+1==n&&map_.right},p.center,p.scale});
  }return true;
 }
public:
 static constexpr int split_level=5;
 std::string reason="stream_not_started";
 PattersonPanel(const Geometry&p,double a,double b,bool left,bool right,AngularOptions options,std::shared_ptr<SharedRadiusCache<Gradient>> shared,double absolute,double relative,bool uniform,bool weighted,double limb,bool):p_(p),map_{a,b,left,right},options_(options),shared_(std::move(shared)),relative_(relative),absolute_(absolute),uniform_weight_(1-limb),limb_weight_(limb),safe_lo_(a),safe_hi_(b),uniform_(uniform),weighted_(weighted){zero_errors_.fill(INFINITY);
#ifdef LCBININT_TRIPLE_PREPARED_PAIR
  if(shared_){if(!shared_->coefficient_frames)shared_->coefficient_frames=std::make_shared<root_pair_detail::PreparedFrames>();context_->frames=shared_->coefficient_frames;}
  else context_->frames=std::make_shared<root_pair_detail::PreparedFrames>();
#endif
 }
 ~PattersonPanel(){
#ifdef LCBININT_TRIPLE_DIAGNOSTIC_TUNING
  if(trace_active_&&level_){PattersonRecord r{map_.a,map_.b,radial_error_,inner_error_,level_,context_->points.size(),accepted_,{}};for(const auto& c:cells_)r.cells.push_back({double(c.kind),c.coordinates.a,c.coordinates.b,c.center,c.scale});patterson_records.push_back(std::move(r));}
#endif
 }
 void set_events(const std::vector<RadialEvent>& e){events_=e;hints_.clear();const double match=64*std::numeric_limits<double>::epsilon()*(1+map_.b);for(const auto& event:e)if(std::abs(event.radius-map_.a)<match||std::abs(event.radius-map_.b)<match){const double theta=(event.reciprocal?std::acos(-1.):0)+2*std::atan(event.coordinate);shape_gradient_detail::Ray ray(p_,event.radius);double error=0,curvature=0;const auto q=ray.sample<false>(theta,error,&curvature);if(curvature!=0&&std::isfinite(curvature)&&std::isfinite(q.dR))hints_.push_back({event.radius,theta,-2*q.dR/curvature});}}
 void inherit_stream(const PattersonPanel& parent){context_=parent.context_;owns_context_=false;parent.trace_active_=false;events_=parent.events_;hints_=parent.hints_;}
 void set_radial_motion(double origin,const std::array<double,8>& base,const std::array<double,8>& slope){origin_=origin;base_=base;slope_=slope;moving_=true;}
 bool has_radial_motion()const{return moving_;}double motion_origin()const{return origin_;}const auto& motion_base()const{return base_;}const auto& motion_slope()const{return slope_;}
 void set_certified_band(const AngularTopology& t,double lo,double hi){band_=t;safe_lo_=lo;safe_hi_=hi;}
 const auto& band_topology()const{return band_;}double safe_lo()const{return safe_lo_;}double safe_hi()const{return safe_hi_;}
 const auto& result()const{return accepted_;}double radial_error()const{return radial_error_;}double inner_error()const{return inner_error_;}
 const auto& gradient_radial_errors()const{return zero_errors_;}const auto& gradient_inner_errors()const{return zero_errors_;}
 std::size_t geometry_promotions()const{return 0;}
 const ShapeGradientResult& work()const{static const ShapeGradientResult empty{};return owns_context_?context_->work:empty;}
 bool refine(int requested,int angular){
  if(uniform_&&band_&&band_->roots.empty()&&band_->arcs.size()==1&&band_->arcs[0].hi-band_->arcs[0].lo>=2*std::acos(-1.)-1e-12){
   const double pi=std::acos(-1.);accepted_={};accepted_.f0=pi*(map_.b-map_.a)*(map_.a+map_.b);
   for(int j=0;j<8;++j){const double a=base_[j]+slope_[j]*(map_.a-origin_),b=base_[j]+slope_[j]*(map_.b-origin_);accepted_.df0[j]=2*pi*(map_.b*b-map_.a*a);}
   radial_error_=16*std::numeric_limits<double>::epsilon()*std::abs(accepted_.f0);inner_error_=0;accepted_.angular_error=radial_error_;accepted_.gradient_error.fill(INFINITY);level_=std::max(level_,requested);angular_level_=std::max(angular_level_,angular);reason="stream_full_annulus_exact";return true;
  }
  if(cells_.empty()){
   real_cells();const auto& probes=patterson_rule(2);
   for(const auto& cell:cells_)for(double x:probes.x){Point* geometry=nullptr;if(!geometry_point(mapped(cell,x)[0],geometry))return false;}
   complex_cells();
   for(auto& cell:cells_){const auto final_probes=integration_rule(2,weighted_&&cell.kind==0);for(double x:final_probes.x){Point* geometry=nullptr;if(!geometry_point(mapped(cell,x)[0],geometry))return false;}build_curve(cell,2);}
  }
  if(requested<=level_)return true;auto previous=accepted_;bool have=level_>0;
  for(int lev=std::max(1,level_+1);lev<=requested;++lev){RadiusIntegral<true> next;double inner=0,detail=0,cell_error=0;std::vector<std::array<double,2>> next_cells;
   for(auto& cell:cells_){const double start0=next.f0,starth=next.fh;const bool weighted=weighted_&&cell.kind==0;const auto rule=integration_rule(lev,weighted);const auto limb_rule=integration_rule(lev,weighted,true);
    std::vector<RadiusIntegral<false>> samples(rule.x.size());
    for(std::size_t k=0;k<rule.x.size();++k){const double x=rule.x[k],shape=(1-x)*(1+x);const auto node=mapped(cell,x);AngularTopology predicted;const bool predicted_ok=predict(cell,x,predicted);Point* cached=nullptr;if(!point(node[0],cached,predicted_ok?&predicted:nullptr))return false;const auto& value=cached->value;
     const double wu=rule.w[k]*node[1]*(weighted?1/std::sqrt(shape):1),wh=limb_rule.w[k]*node[1]*(weighted?1/shape:1);
     samples[k].f0=node[1]*(weighted?1/std::sqrt(shape):1)*value.f0;samples[k].fh=node[1]*(weighted?1/shape:1)*value.fh;
     next.f0+=wu*value.f0;next.fh+=wh*value.fh;next.endpoint_error+=std::abs(rule.w[k]*node[1])*value.endpoint_error;inner+=limb_weight_*std::abs(wh)*cached->angular_error;
     for(int j=0;j<8;++j){next.df0[j]+=wu*(value.uniform[j]+slope_[j]*value.f0);next.dfh[j]+=wh*(value.limb[j]+slope_[j]*value.fh);}
    }
    if(lev==3)build_curve(cell,3);
    const std::array<double,2> cell_value{next.f0-start0,next.fh-starth};const auto index=next_cells.size();
    if(have&&index<previous_cells_.size())cell_error+=uniform_weight_*std::abs(cell_value[0]-previous_cells_[index][0])+limb_weight_*std::abs(cell_value[1]-previous_cells_[index][1]);
    next_cells.push_back(cell_value);
    if(lev>1){
     if(weighted)detail+=uniform_weight_*panel_detail::interpolation_detail(rule,samples,[](const auto& a){return a.f0;})+limb_weight_*panel_detail::interpolation_detail(limb_rule,samples,[](const auto& a){return a.fh;});
     else detail+=panel_detail::interpolation_detail(rule,samples,[&](const auto& a){return uniform_weight_*a.f0+limb_weight_*a.fh;});
    }
   }
   radial_error_=have&&previous_cells_.size()==next_cells.size()?cell_error:INFINITY;
   radial_error_=std::max(radial_error_,(QuadratureErrorPolicy::weighted_detail_floor/QuadratureErrorPolicy::difference_safety)*detail);
   // Never accept a one/three-node coincidence as a geometry certificate.
   const auto tuning=active_patterson_tuning();const int minimum=weighted_&&!uniform_?4:(map_.a>=tuning.selected_lo&&map_.b<=tuning.selected_hi?tuning.minimum_radial:3);
   if(lev<minimum)radial_error_=INFINITY;

   inner_error_=inner;next.angular_error=radial_error_+inner;next.gradient_error.fill(INFINITY);next.normalized_gradient_errors=true;
   previous=next;previous_cells_=std::move(next_cells);have=true;
   if(lev==2&&complex_cells()){
    // The old nodes remain cached as continuation/discovery work. Rebuild
    // only the coarse rule on the new coordinates before forming a nested
    // difference; two different coordinate systems are not an embedded pair.
    have=false;previous_cells_.clear();--lev;continue;
   }
   level_=lev;
  }
  accepted_=previous;angular_level_=angular;reason="stream_completed";return true;
 }
};
template<bool Gradient=true> IntegrationResult<Gradient> integrate_patterson(const Geometry& p,double limb,IntegrationOptions options={},const RadialEventPlan* plan=nullptr){
 static_assert(Gradient,"dedicated derivative stream");options.gradient_value_mesh=true;
 return integrate_coupled<Gradient,PattersonPanel>(p,limb,options,plan);
}
}
