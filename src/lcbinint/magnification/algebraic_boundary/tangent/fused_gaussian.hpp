#pragma once
#include "geometry.hpp"
#include <boost/math/quadrature/gauss_kronrod.hpp>
#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>
namespace lcbinint::algebraic_boundary::tangent::fused_gradient {
struct GaussianReplayFailure {
 AdaptiveStop reason;
 std::size_t node_evaluations;
 double radius=0;
 int rejection=-1;
 int order=0;
};
struct GaussianFoldNode {
 long double offset_sine;
 long double jacobian_sine;
 double double_jacobian_sine;
};
struct GaussianRule {
 std::vector<double> x,w;
 std::vector<GaussianFoldNode> fold;
};
struct IncompleteTangentCandidate:std::runtime_error {
 std::size_t node_evaluations;
 IncompleteTangentCandidate(const char* message,std::size_t nodes):
     std::runtime_error(message),node_evaluations(nodes){}
};
inline const geometry_experiment::Pair* gaussian_panel_pair(const AdaptivePanel& panel) {
 const geometry_experiment::Pair* hot=nullptr;
 if(!geometry_experiment::active)return hot;
 const double mid=com_tangent_replay?.5*(panel.map.a+panel.map.b):
     panel.map(.5*(panel.xl+panel.xr))[0];
 for(const auto& pair:*geometry_experiment::active) {
  const double matching=std::min(pair.scale*.25,1e-10*(1+std::fabs(pair.center)));
  const bool touches_left=(com_tangent_replay||panel.xl==-1) &&
      (std::fabs(panel.map.a-pair.left)<matching||std::fabs(panel.map.a-pair.right)<matching);
  const bool touches_right=(com_tangent_replay||panel.xr==1) &&
      (std::fabs(panel.map.b-pair.left)<matching||std::fabs(panel.map.b-pair.right)<matching);
  if(pair.real && !touches_left && !touches_right)continue;
  if(mid>pair.band_lo&&mid<pair.band_hi &&
     (!hot||std::fabs(mid-pair.center)<std::fabs(mid-hot->center)))hot=&pair;
 }
 return hot;
}
inline bool gaussian_panel_split_needed(const AdaptivePanel& panel) {
 if(com_tangent_replay||!geometry_experiment::active)return false;
 auto left=panel,right=panel;
 left.xr=right.xl=.5*(panel.xl+panel.xr);
 const auto* first=gaussian_panel_pair(left);
 const auto* last=gaussian_panel_pair(right);
 return first && last && first!=last && first->real && last->real;
}
inline std::vector<AdaptivePanel> gaussian_panel_pieces(const AdaptivePanel& panel) {
 if(gaussian_panel_split_needed(panel)) {
  auto left=panel,right=panel;
  left.xr=right.xl=.5*(panel.xl+panel.xr);
  return {left,right};
 }
 return {panel};
}
inline void prepare_fold_nodes(GaussianRule& rule) {
 constexpr long double pi=3.1415926535897932384626433832795029L;
 // Whole fold panels share these angles even when their radii differ.
 for(double x:rule.x) {
  const long double t=(1.L+x)*.5L;
  rule.fold.push_back({sinl(kAngularPi*.5L*std::min(t,1-t)),sinl(pi*t),
                       std::sin(kAngularPi*((1+x)*.5))});
 }
}

// Store nodes in the descending order used by the root continuation.
template<int N> inline GaussianRule make_kronrod_rule() {
 using K=boost::math::quadrature::gauss_kronrod<double,N>;
 GaussianRule rule;
 for (int i=N/2;i>=-(N/2);--i) {
  rule.x.push_back(i<0?-K::abscissa()[-i]:K::abscissa()[i]);
  rule.w.push_back(K::weights()[std::abs(i)]);
 }
 prepare_fold_nodes(rule);
 return rule;
}
inline GaussianRule make_gaussian_rule(int n){
 GaussianRule rule;rule.x.resize(n);rule.w.resize(n);
 constexpr long double pi=3.1415926535897932384626433832795029L;
 for(int i=0;i<(n+1)/2;++i){
  long double z=std::cos(pi*(i+.75L)/(n+.5L)),dp=0;
  for(int iter=0;iter<32;++iter){
   long double p=1,old=0;
   for(int j=1;j<=n;++j){const auto next=((2*j-1)*z*p-(j-1)*old)/j;old=p;p=next;}
   dp=n*(z*p-old)/(z*z-1);const auto step=p/dp;z-=step;
   if(std::fabs(step)<4*std::numeric_limits<long double>::epsilon())break;
  }
  const double w=double(2/((1-z*z)*dp*dp));
  rule.x[i]=double(z);rule.x[n-i-1]=double(-z);rule.w[i]=rule.w[n-i-1]=w;
 }
 prepare_fold_nodes(rule);
 return rule;
}
// Each immutable table is initialized once, with C++ thread-safe local statics.
template<int N> inline const GaussianRule& fixed_gaussian_rule() {
 static const GaussianRule rule=make_gaussian_rule(N);return rule;
}
inline const GaussianRule& gaussian_rule(int n) {
 switch(n) {
 case 15:{static const auto rule=make_kronrod_rule<15>();return rule;}
 case 31:{static const auto rule=make_kronrod_rule<31>();return rule;}
 case 64:return fixed_gaussian_rule<64>();
 case 128:return fixed_gaussian_rule<128>();
 case 14:return fixed_gaussian_rule<14>();
 case 30:return fixed_gaussian_rule<30>();
 case 62:return fixed_gaussian_rule<62>();
 case 126:return fixed_gaussian_rule<126>();
 case 254:return fixed_gaussian_rule<254>();
 case 510:return fixed_gaussian_rule<510>();
 default:throw std::invalid_argument("unsupported deferred Gaussian order");
 }
}
// On a regular panel, both Kronrod rules contain their Gauss nodes
// at the odd indices. Compare all six integrals on those same samples.
template<class Eval>
inline AdaptiveResult gaussian_replay_fixed(AdaptiveWorkspace&workspace,const AdaptiveConfig&cfg,Eval&&eval,std::size_t primal_nodes,int reliability_retry=0,int forced_order=0,const std::vector<AdaptivePanel>* selected=nullptr,bool* embedded_agrees=nullptr,double agreement_rtol=1e-10){
 AdaptiveResult result;std::array<adaptive_detail::Sum,5> sum;
 adaptive_detail::Sum value_sum;
 bool valid=true;AdaptiveStop failure=AdaptiveStop::TopologyUnresolved;
 double failed_radius=0;
 int failed_rejection=-1;
 for(const auto&panel:selected?*selected:workspace.panels)if(panel.active){
  const auto* hot=gaussian_panel_pair(panel);
  // Mixed product integration: exact for A(x)+sqrt(1-x^2)*B(x),
  // with quadratic A and B, including the smooth background. The seven
  // fixed cosine nodes stay away from rounded physical endpoints.
  const bool pair_interior=hot&&hot->real&&!hot->upper_edge&&!hot->lower_edge&&panel.xl==-1&&panel.xr==1&&
      std::fabs(panel.map.a-hot->left)<std::min(hot->scale*.25,1e-10*(1+hot->left))&&
      std::fabs(panel.map.b-hot->right)<std::min(hot->scale*.25,1e-10*(1+hot->right));
  if(!forced_order && pair_interior){
   const int weighted_level=cfg.initial_level;
   const std::array<double,7> mixed_x{{0.92387953251128674,0.70710678118654757,0.38268343236508978,0,-0.38268343236508978,-0.70710678118654757,-0.92387953251128674}};
   const std::array<double,7> mixed_w{{0.22294318587385589,0.079567012897208009,0.7050754885397208,-0.015171374621569443,0.7050754885397208,0.079567012897208009,0.22294318587385589}};
   AdaptiveSample previous;bool have_previous=false;
   const long double a=(long double)panel.map.a+panel.left_radius_lo;
   const long double b=(long double)panel.map.b+panel.right_radius_lo;
   for(size_t k=0;k<mixed_x.size();++k){
    const double x=mixed_x[k];
    const long double radius=a+(b-a)*(1.L+x)*.5L;
    const double R=double(radius),lo=double(radius-(long double)R),jac=double((b-a)*.5L);
    if(primal_nodes+result.stats.node_evaluations>=cfg.max_node_evals){valid=false;failure=AdaptiveStop::BudgetExceeded;break;}
    auto sample=eval(R,jac,panel.evaluator_cell,have_previous?&previous:nullptr,false,lo,weighted_level,nullptr);
    ++result.stats.node_evaluations;
    if(!sample.reliable&&have_previous&&primal_nodes+result.stats.node_evaluations<cfg.max_node_evals){sample=eval(R,jac,panel.evaluator_cell,nullptr,true,lo,weighted_level,nullptr);++result.stats.node_evaluations;}
    if(!sample.reliable){valid=false;break;}
    value_sum.add(mixed_w[k]*sample.value[0]);
    for(int j=0;j<5;++j){
     const double term=mixed_w[k]*sample.value[j+1];
     valid=valid&&std::isfinite(term);sum[j].add(term);
    }
    sample.R=R;previous=std::move(sample);have_previous=true;
   }
   if(!valid)break;
   continue;
  }
  if(!forced_order && panel.depth==0&&!hot&&!(geometry_experiment::active&&!geometry_experiment::active->empty())){value_sum.add(panel.q[0]);for(int j=0;j<5;++j)sum[j].add(panel.q[j+1]);continue;}

  const int level=std::max(cfg.initial_level,panel.level);
  const auto&rule=gaussian_rule(forced_order?forced_order:(reliability_retry?14:(hot?64:((1<<level)-1)*2)));
  const double half=.5*(panel.xr-panel.xl),mid=.5*(panel.xr+panel.xl);
  std::vector<std::pair<double,const AdaptiveSample*>> anchors;
  for(int id:panel.samples)if(id>=0 && workspace.samples[id].reliable)
   anchors.emplace_back(workspace.samples[id].R,&workspace.samples[id]);
  std::sort(anchors.begin(),anchors.end(),[](const auto&a,const auto&b){return a.first<b.first;});
  AdaptiveSample previous;bool have_previous=false;
  const bool whole_fold=!hot && panel.xl==-1 && panel.xr==1 &&
      (panel.depth==0 || !cfg.fold_maps || (panel.map.left && panel.map.right));
  std::array<adaptive_detail::Sum,6> embedded;
  for(size_t k=0;k<rule.x.size();++k){
   const double x=mid+half*rule.x[k];
   auto map=panel.map;if(hot&&panel.weighted)map.left=map.right=true;
   if(panel.depth==0||!cfg.fold_maps)map.left=map.right=true;
   std::array<double,2> mapped{};
   double jac=0,radius_lo=0;
   if(whole_fold) {
    const auto& node=rule.fold[k];
    const long double a=(long double)map.a+panel.left_radius_lo;
    const long double b=(long double)map.b+panel.right_radius_lo;
    const long double w=b-a,z=node.offset_sine;
    const long double radius=x<=0?a+w*z*z:b-w*z*z;
    mapped[0]=double(radius);
    radius_lo=double(radius-(long double)mapped[0]);
    if(panel.left_radius_lo!=0 || panel.right_radius_lo!=0) {
     constexpr long double pi=3.1415926535897932384626433832795029L;
     jac=double(pi*w*.25L*node.jacobian_sine);
    } else jac=kAngularPi*(map.b-map.a)*.25*node.double_jacobian_sine;
   } else {
    mapped=map(x);
    if(panel.left_radius_lo!=0 || panel.right_radius_lo!=0) {
     const long double a=(long double)panel.map.a+panel.left_radius_lo;
     const long double b=(long double)panel.map.b+panel.right_radius_lo,t=(1.L+x)*.5L,w=b-a;
     constexpr long double pi=3.1415926535897932384626433832795029L;
     if(map.left && map.right) {
      const long double z=std::sin(pi*.5L*(t<=.5L?t:1-t));
      mapped={double(t<=.5L?a+w*z*z:b-w*z*z),double(pi*w*.25L*std::sin(pi*t))};
     } else if(map.left)mapped={double(a+w*t*t),double(w*t)};
     else if(map.right)mapped={double(b-w*(1-t)*(1-t)),double(w*(1-t))};
     else mapped={double(a+w*t),double(w*.5L)};
    }
    jac=mapped[1]*half;
    if(hot&&!hot->real){
     const double lo=map(panel.xl)[0],hi=map(panel.xr)[0];
     FoldRadialMap hyperbolic{std::asinh((lo-hot->center)/hot->scale),std::asinh((hi-hot->center)/hot->scale),map.left&&panel.xl==-1,map.right&&panel.xr==1};
     const auto y=hyperbolic(rule.x[k]);mapped[0]=hot->center+hot->scale*std::sinh(y[0]);jac=hot->scale*std::cosh(y[0])*y[1];
    }

    if(!hot) {
     const long double a=(long double)panel.map.a+panel.left_radius_lo;
     const long double b=(long double)panel.map.b+panel.right_radius_lo;
     const long double t=(1.L+x)*.5L,w=b-a;
     long double radius;
     if(map.left&&map.right) {
      const long double z=sinl(kAngularPi*.5L*(t<=.5L?t:1-t));
      radius=t<=.5L?a+w*z*z:b-w*z*z;
     } else if(map.left)radius=a+w*t*t;
     else if(map.right)radius=b-w*(1-t)*(1-t);
     else radius=a+w*t;
     mapped[0]=double(radius);
     radius_lo=double(radius-(long double)mapped[0]);
    }
   }
   if(hot&&hot->real){
    const double matching=std::min(hot->scale*.25,1e-10*(1+std::fabs(hot->center)));
    const bool left=std::fabs(panel.map.b-hot->left)<matching;
    const bool right=std::fabs(panel.map.a-hot->right)<matching;
    if(left||right){
     const long double a=(long double)panel.map.a+panel.left_radius_lo;
     const long double b=(long double)panel.map.b+panel.right_radius_lo;
     auto bound=[&](double x){if(x==-1)return a;if(x==1)return b;const long double t=(1.L+x)*.5L,w=b-a;
      if(map.left&&map.right){const long double s=sinl(3.1415926535897932384626433832795029L*t*.5L);return a+w*s*s;}
      if(map.left)return a+w*t*t;if(map.right)return b-w*(1-t)*(1-t);return a+w*t;
     };
     const long double lo=bound(panel.xl),hi=bound(panel.xr),critical=left?b:a,scale=hot->scale;
     auto y=[&](long double R){const long double distance=left?critical-R:R-critical;return 2*asinhl(sqrtl(distance/(2*scale)));};
     FoldRadialMap hyperbolic{double(y(lo)),double(y(hi)),
        map.left&&panel.xl==-1&&!right,map.right&&panel.xr==1&&!left};
     auto yy=hyperbolic(rule.x[k]);const long double sh=sinhl((long double)yy[0]*.5L);
     const long double radius=critical+(left?-1:1)*2*scale*sh*sh;
     mapped[0]=double(radius);radius_lo=double(radius-(long double)mapped[0]);
     jac=double((left?-1:1)*scale*sinhl((long double)yy[0])*yy[1]);
    }
   }
   const double R=mapped[0];
   auto near=std::lower_bound(anchors.begin(),anchors.end(),R,[](const auto&a,double r){return a.first<r;});
   const AdaptiveSample*anchor=nullptr;
   auto consider=[&](const AdaptiveSample*s){if(s && (!anchor || std::fabs(s->R-R)<std::fabs(anchor->R-R)))anchor=s;};
   if(near!=anchors.end())consider(near->second);
   if(near!=anchors.begin())consider(std::prev(near)->second);
   if(have_previous)consider(&previous);
   if(primal_nodes+result.stats.node_evaluations>=cfg.max_node_evals) {
    valid=false;failure=AdaptiveStop::BudgetExceeded;break;
   }
   auto sample=eval(R,jac,panel.evaluator_cell,anchor,false,radius_lo,level,nullptr);
   ++result.stats.node_evaluations;
   if(!sample.reliable && anchor && primal_nodes+result.stats.node_evaluations<cfg.max_node_evals){sample=eval(R,jac,panel.evaluator_cell,nullptr,true,radius_lo,level,nullptr);++result.stats.node_evaluations;}
   if(!sample.reliable){valid=false;failed_radius=R;failed_rejection=int(sample.reject_reason);break;}
   if(embedded_agrees && (k%2)==1) {
    const int center=forced_order/2;
    const int index=std::abs(int(k)-center)/2;
    const double weight=forced_order==15?boost::math::quadrature::gauss<double,7>::weights()[index]:
        boost::math::quadrature::gauss<double,15>::weights()[index];
    for(int axis=0;axis<6;++axis)embedded[axis].add(weight*sample.value[axis]);
   }
   value_sum.add(rule.w[k]*sample.value[0]);
   for(int j=0;j<5;++j){valid=valid && std::isfinite(sample.value[j+1]);sum[j].add(rule.w[k]*sample.value[j+1]);}
   sample.R=R;previous=std::move(sample);have_previous=true;
  }
  if(embedded_agrees && valid) {
   // Require componentwise agreement, including cancelling gradients. The
   // absolute floor keeps a vanishing component from requiring exact equality.
   *embedded_agrees=true;
   for(int axis=0;axis<6;++axis) {
    const double high=axis==0?value_sum.get():sum[axis-1].get();
    if(!(std::abs(high-embedded[axis].get())<=agreement_rtol*std::max(1.e-12,std::abs(high))))
     *embedded_agrees=false;
   }
  }
  if(!valid)break;
 }
 // A desingularized panel may place its highest-order nodes closer to a
 // fold than its endpoint roots can resolve. Retry a fixed interior rule only
 // after geometry evaluation failed; this does not inspect gradient errors.
 if(!forced_order&&!valid&&failure==AdaptiveStop::TopologyUnresolved&&reliability_retry==0){
  reliability_retry_used=true;
  try {
   auto retry=gaussian_replay_fixed(workspace,cfg,eval,primal_nodes+result.stats.node_evaluations,1);
   retry.stats.node_evaluations+=result.stats.node_evaluations;return retry;
  } catch(GaussianReplayFailure& retry) {
   retry.node_evaluations+=result.stats.node_evaluations;throw;
  }
 }
 for(int j=0;j<5;++j)valid=valid&&std::isfinite(sum[j].get());
 if(!valid)throw GaussianReplayFailure{failure,result.stats.node_evaluations,failed_radius,failed_rejection,forced_order};
 for(int j=0;j<5;++j){result.grad_mu[j]=sum[j].get();result.grad_quality[j]=GradientQuality::FiniteValid;result.grad_reason[j]=GradientReason::Computed;}
 result.mu=value_sum.get();
 result.stop=AdaptiveStop::Converged;
 return result;
}

// A single fold-mapped panel can span many radial scales around the origin.
// A converged flux on that panel does not resolve a narrow derivative peak.
// Subdivide only the tangent quadrature, in the original map coordinate.
template<class Eval>
inline bool resolve_wide_panel(AdaptiveWorkspace& workspace,const AdaptiveConfig& cfg,
    Eval& eval,const AdaptivePanel& panel,std::size_t primal_nodes,std::size_t& used,
    double& value,std::array<double,5>& gradient) {
    struct Piece {double lo,hi; int depth;};
    std::vector<Piece> pending{{panel.xl,panel.xr,0}};
    adaptive_detail::Sum flux;
    std::array<adaptive_detail::Sum,5> sums;
    std::vector<AdaptivePanel> selected{panel};
    const double tolerance=std::clamp(cfg.tol.mu_rtol*.1,1e-9,1e-5);
    while(!pending.empty()) {
        const auto piece=pending.back();
        pending.pop_back();
        selected[0].xl=piece.lo;
        selected[0].xr=piece.hi;
        bool agrees=false;
        auto local=gaussian_replay_fixed(workspace,cfg,eval,primal_nodes+used,
            0,31,&selected,&agrees,tolerance);
        used+=local.stats.node_evaluations;
        if(!agrees) {
            if(piece.depth==8)return false;
            const double mid=(piece.lo+piece.hi)*.5;
            pending.push_back({mid,piece.hi,piece.depth+1});
            pending.push_back({piece.lo,mid,piece.depth+1});
            continue;
        }
        flux.add(local.mu);
        for(int j=0;j<5;++j)sums[j].add(local.grad_mu[j]);
    }
    value=flux.get();
    for(int j=0;j<5;++j)gradient[j]=sums[j].get();
    return true;
}

// Lives for one frontier call. A geometry-only retry can reuse a completed
// regular panel when the scalar mesh and its physical boundaries are identical.
using RegularPanelIntegrals=std::vector<std::optional<AdaptiveVector>>;

template<class Eval>
inline AdaptiveResult gaussian_replay(AdaptiveWorkspace& workspace,const AdaptiveConfig& cfg,
    Eval&& eval,std::size_t primal_nodes,bool converged_value_mesh=false,
    RegularPanelIntegrals* save=nullptr,const RegularPanelIntegrals* previous=nullptr) {
 const PreciseTangentScope precision_scope;
 {
  AdaptiveResult result;
  AdaptiveConfig replay_config=cfg;
  const auto active_panels=std::count_if(workspace.panels.begin(),workspace.panels.end(),
      [](const auto& panel){return panel.active;});
  if(active_panels==0)throw GaussianReplayFailure{AdaptiveStop::TopologyUnresolved,0};
  std::size_t completion_nodes=0;
  for(const auto& panel:workspace.panels)if(panel.active)
   completion_nodes+=216*(gaussian_panel_split_needed(panel)?2:1);
  replay_config.max_node_evals=std::max(cfg.max_node_evals,primal_nodes+completion_nodes);
  std::array<adaptive_detail::Sum,5> sums;
  adaptive_detail::Sum value_sum;
  const bool try_embedded=converged_value_mesh && cfg.fused_value_mesh && !com_tangent_replay &&
      cfg.tol.mu_rtol>=1e-6;
  // Compare the flux and all five tangents separately, at a fraction of
  // the flux tolerance. This selects a quadrature order on this panel only.
  const double agreement_rtol=std::min(1e-7,cfg.tol.mu_rtol*.001);
  if(save && converged_value_mesh)save->resize(workspace.panels.size());
  for(size_t index=0;index<workspace.panels.size();++index) {
   const auto& panel=workspace.panels[index];
   if(!panel.active)continue;
   if(converged_value_mesh && panel.joint_converged) {
    value_sum.add(panel.q[0]);
    for(int axis=0;axis<5;++axis)sums[axis].add(panel.q[axis+1]);
    continue;
   }
   const auto selected=gaussian_panel_pieces(panel);
   bool computed=false;
   GaussianReplayFailure last_failure{AdaptiveStop::TopologyUnresolved,0};
   std::array<double,5> candidate{};
   double candidate_value=0;
   // G15 is embedded in K31, so testing agreement adds no radial solves.
   // Reserve the full original retry budget, including split pieces and
   // cold retries, before spending up to two evaluations per probe node.
   const bool regular_panel=selected.size()==1 && !gaussian_panel_pair(panel);
   if(previous && converged_value_mesh && regular_panel && index<previous->size() &&
      (*previous)[index]) {
     const auto& cached=*(*previous)[index];
     value_sum.add(cached[0]);
     for(int axis=0;axis<5;++axis)sums[axis].add(cached[axis+1]);
     continue;
   }
   const bool probe_budget=primal_nodes+result.stats.node_evaluations+
       completion_nodes+2*31<cfg.max_node_evals;
   // Keep the subdivision check for wide panels with narrow derivative peaks.
   const bool wide_panel=regular_panel && probe_budget && !com_tangent_replay &&
       panel.level>0 && panel.map.a>0 && panel.map.b>16*panel.map.a;
   const bool screen=try_embedded && regular_panel && probe_budget && !wide_panel;
   if(wide_panel) {
     try {
       auto probe_config=cfg;
       probe_config.max_node_evals-=completion_nodes;
       computed=resolve_wide_panel(workspace,probe_config,eval,panel,primal_nodes,
           result.stats.node_evaluations,candidate_value,candidate);
     } catch(const GaussianReplayFailure& failure) {
       result.stats.node_evaluations+=failure.node_evaluations;
       last_failure=failure;
     }
   }
   // Smooth, regular spans can finish on K15 when its embedded G7
   // agrees in flux and every tangent. Keep the original K31 budget
   // in reserve, including a possible cold retry at every node.
   const bool cheap_screen=screen && panel.level<=4 && panel.map.a>0 &&
       panel.map.b<=16*panel.map.a && !panel.depth &&
       primal_nodes+result.stats.node_evaluations+completion_nodes+2*(15+31)<cfg.max_node_evals;
   for(int order:{15,31,64,30,14}) {
    if(computed)break;
    if((order==15 && !cheap_screen) || (order==31 && !screen))continue;
    bool agrees=false;
    try {
     const auto piece=gaussian_replay_fixed(workspace,replay_config,eval,
         primal_nodes+result.stats.node_evaluations,0,order,&selected,(order==15 || order==31)?&agrees:nullptr,agreement_rtol);
     result.stats.node_evaluations+=piece.stats.node_evaluations;
     if((order==15 || order==31) && !agrees) {
      continue;
     }
     candidate=piece.grad_mu;candidate_value=piece.mu;computed=true;break;
    } catch(const GaussianReplayFailure& failure) {
     result.stats.node_evaluations+=failure.node_evaluations;
     last_failure=failure;
    }
   }
   if(!computed) {
    if(cfg.fused_value_mesh||panel.depth!=0||panel.level<=0) {
     last_failure.node_evaluations=result.stats.node_evaluations;
     throw last_failure;
    }
    candidate_value=panel.q[0];
    for(int axis=0;axis<5;++axis) {
     candidate[axis]=panel.q[axis+1];
     if(!std::isfinite(candidate[axis]))
      throw GaussianReplayFailure{AdaptiveStop::TopologyUnresolved,result.stats.node_evaluations};
    }
   }
   if(save && converged_value_mesh && regular_panel && computed) {
    auto& cached=(*save)[index].emplace();
    cached[0]=candidate_value;
    std::copy(candidate.begin(),candidate.end(),cached.begin()+1);
   }
   value_sum.add(candidate_value);
   for(int axis=0;axis<5;++axis)sums[axis].add(candidate[axis]);
  }
  for(int axis=0;axis<5;++axis) {
   result.grad_mu[axis]=sums[axis].get();
   result.grad_quality[axis]=GradientQuality::FiniteValid;
   result.grad_reason[axis]=GradientReason::Computed;

  }
  result.mu=value_sum.get();
  result.stop=AdaptiveStop::Converged;
  return result;
 }
}
}
