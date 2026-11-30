// Close-root geometry detector used by the compiled gradient API.
#pragma once
#include "lcbinint/magnification/algebraic_boundary/tangent/radial_events.hpp"
#include "lcbinint/magnification/algebraic_boundary/tangent/cells.hpp"
#include "fused_geometry_screen.hpp"
#include "fp_env.hpp"
namespace lcbinint::algebraic_boundary::tangent::geometry_experiment {
using Q=__float128;
}
#include "fused_geometry_exact.hpp"
#include "stationary_brackets.hpp"
namespace lcbinint::algebraic_boundary::tangent::geometry_experiment {
struct Pair {double center=0,scale=0,left=0,right=0,band_lo=0,band_hi=0;bool real=false,existing=false,upper_edge=false,lower_edge=false;};
// Existing support edges are normal image endpoints. Only mutually closest
// INTERNAL physical folds are candidates for additional near-pair treatment.
inline std::vector<Pair> known_internal_pairs(const PrimaryFrame&pf,const TopologyResult&topo,int resolution){
 const ScopedNoFlushDenormals proof_environment;
 std::vector<Pair> out;
 std::optional<ScreenBlocks<ScreenInterval>> blocks;
 std::optional<ScreenBlocks<positive_detail::Ball>> precise;
 auto isolated=[&](const auto&source,double center,double radius){auto p=source.disk(pf,center,radius);double rest=0;for(int k=0;k<=p.degree;++k)if(k!=2)rest=screen_up(rest+screen_upper(p.c[k]));return screen_lower(p.c[2])>rest;};
 for(size_t first=0;first<topo.cells.size();){
  if(topo.cells[first].kind==ArcKind::kEmpty){++first;continue;}
  size_t last=first;while(last+1<topo.cells.size()&&topo.cells[last+1].kind!=ArcKind::kEmpty)++last;
  if(last-first<2){first=last+1;continue;}
  double lo=topo.cells[first].r_lo,hi=topo.cells[last].r_hi;
  std::vector<double> events;
  for(const auto&e:topo.events)if(e.physically_real&&e.radius>=lo&&e.radius<=hi)events.push_back(e.radius);
  std::sort(events.begin(),events.end());events.erase(std::unique(events.begin(),events.end()),events.end());
  for(size_t k=1;k+2<events.size();++k){double a=events[k],b=events[k+1],gap=b-a;
   if(!(a>lo&&b<hi&&gap<events[k]-events[k-1]&&gap<events[k+2]-events[k+1]&&.5*gap<(hi-lo)/resolution))continue;
   const Q av=Q(a)*a,bv=Q(b)*b;const double center=double((av+bv)/2),radius=std::nextafter(double(bv-av),INFINITY);
   if(!blocks)blocks.emplace(pf);bool ok=isolated(*blocks,center,radius);
   if(!ok){if(!precise)precise.emplace(pf);ok=isolated(*precise,center,radius);}
   if(ok){Pair pair;pair.center=a+gap*.5;pair.scale=gap*.5;pair.left=a;pair.right=b;pair.band_lo=lo;pair.band_hi=hi;pair.real=pair.existing=true;out.push_back(pair);}
  }
  first=last+1;
 }
 return out;
}
// A physically isolated real fold pair can also sit at the outer support edge.
// Keep this detector separate from internal-pair replay: the caller uses it to
// select a regular radial chart for the contact derivative.
inline std::vector<Pair> known_edge_pairs(const PrimaryFrame&pf,
        const TopologyResult&topo,int resolution,bool upper,bool* unresolved_out=nullptr) {
 const ScopedNoFlushDenormals proof_environment;
 std::vector<Pair> out;
 if(unresolved_out)*unresolved_out=false;
 if(resolution<=0)return out;
 std::optional<ScreenBlocks<ScreenInterval>> blocks;
 std::optional<ScreenBlocks<positive_detail::Ball>> precise;
 auto isolated=[&](const auto&source,double center,double radius){
  auto p=source.disk(pf,center,radius);double rest=0;
  for(int k=0;k<=p.degree;++k)if(k!=2)
   rest=screen_up(rest+screen_upper(p.c[k]));
  return screen_lower(p.c[2])>rest;
 };
 for(size_t first=0;first<topo.cells.size();) {
  if(topo.cells[first].kind==ArcKind::kEmpty){++first;continue;}
  size_t last=first;
  while(last+1<topo.cells.size()&&topo.cells[last+1].kind!=ArcKind::kEmpty)++last;
  const double lo=topo.cells[first].r_lo,hi=topo.cells[last].r_hi;
  std::vector<double> events;
  for(const auto&e:topo.events)
   if(e.physically_real&&e.radius>=lo&&e.radius<=hi)events.push_back(e.radius);
  std::sort(events.begin(),events.end());
  events.erase(std::unique(events.begin(),events.end()),events.end());
  if(events.size()>=3) {
   const double a=upper?events[events.size()-2]:events[0];
   const double b=upper?events.back():events[1],gap=b-a;
   const double previous_gap=upper?a-events[events.size()-3]:events[2]-b;
   const double edge_tol=8*std::numeric_limits<double>::epsilon()*(1+std::fabs(hi));
   const bool at_edge=upper?(a>lo&&hi>=b&&hi-b<=edge_tol):(b<hi&&a>=lo&&a-lo<=edge_tol);
   if(at_edge&&gap>0&&gap<previous_gap&&
      .5*gap<(hi-lo)/resolution) {
    using Q=__float128;
    const Q av=Q(a)*a,bv=Q(b)*b;
    const double center=double((av+bv)/2);
    const double radius=std::nextafter(double(bv-av),INFINITY);
    if(!blocks)blocks.emplace(pf);
    bool ok=isolated(*blocks,center,radius);
    if(!ok) {
     if(!precise)precise.emplace(pf);
     ok=isolated(*precise,center,radius);
    }
    if(ok) {
     Pair pair;pair.center=a+.5*gap;pair.scale=.5*gap;
     pair.left=a;pair.right=b;pair.band_lo=lo;pair.band_hi=hi;
     pair.real=true;pair.existing=true;pair.upper_edge=upper;pair.lower_edge=!upper;out.push_back(pair);
    } else if(unresolved_out) {
     *unresolved_out=true;
    }
   }
  }
  first=last+1;
 }
 return out;
}
inline std::vector<Pair> known_upper_edge_pairs(const PrimaryFrame&pf,
        const TopologyResult&topo,int resolution,bool* unresolved_out=nullptr) {
 return known_edge_pairs(pf,topo,resolution,true,unresolved_out);
}
inline std::vector<Pair> known_lower_edge_pairs(const PrimaryFrame&pf,
        const TopologyResult&topo,int resolution) {
 if(fused_gradient::com_tangent_frame(pf.a,pf.rho))return {};
 return known_edge_pairs(pf,topo,resolution,false);
}
// Stationary isolation is local to seeded support bands; it does not certify
// global image support completeness. Solve D'(v)=0
// before splitting its quadratic normal form; the stationary point is broad
// even when D's two roots are too close for radial quadrature to see.
inline std::vector<Pair> detect(const PrimaryFrame&pf,const TopologyResult&topo,
                               const std::vector<Cplx<double>>&seeds,bool*complete_out=nullptr,int resolution=7) {
 const ScopedNoFlushDenormals proof_environment;
 bool completed=true;
 if(resolution<=0){if(complete_out)*complete_out=false;return {};}
 auto known=known_internal_pairs(pf,topo,resolution);
 auto edge_pairs=known_upper_edge_pairs(pf,topo,resolution);
 auto lower_pairs=known_lower_edge_pairs(pf,topo,resolution);
 known.insert(known.end(),edge_pairs.begin(),edge_pairs.end());
 known.insert(known.end(),lower_pairs.begin(),lower_pairs.end());
 std::vector<bool> needs;
 const char* screen_setting=std::getenv("LCBININT_GEOMETRY_SCREEN");
 if(!screen_setting||screen_setting[0]!='0'){
  needs=screen_bands(pf,topo,resolution);
  if(std::none_of(needs.begin(),needs.end(),[](bool b){return b;})){if(complete_out)*complete_out=true;if(!known.empty())++screen_stats.special_epochs;return known;}
 }
 ++screen_stats.fine_epochs;
 auto c=re_detail::d14_expanded_from_struct(re_detail::d14_struct_build(pf.a,pf.m0,pf.X,pf.Y,pf.rho));
 std::vector<Pair> out=std::move(known);if(c.size()<3){if(complete_out)*complete_out=false;return out;}
 auto jet=[&](Q v){std::array<Q,4> j{};for(int k=int(c.size())-1;k>=0;--k){j[3]=j[3]*v+3*j[2];j[2]=j[2]*v+2*j[1];j[1]=j[1]*v+j[0];j[0]=j[0]*v+c[k];}return j;};
 const int degree=int(c.size())-1;
  using I=positive_detail::Interval<Q>;
  const auto polynomial=positive_detail::polynomial<I>(pf);
  auto dp=positive_detail::derivative(polynomial);
  // All occupied bands use the same derivative polynomial. Build each
  // certification chain once per epoch, including unsuccessful interval builds.
  std::optional<positive_detail::Chain<I>> stationary_chain;
  positive_detail::Chain<positive_detail::Interval<double>> narrow_chain;
  bool stationary_chain_ok=false;
  std::optional<exact_detail::Chain> exact_chain;
  std::optional<StationaryBrackets> stationary;


 for(size_t start=0;start<topo.cells.size();){
  if(topo.cells[start].kind==ArcKind::kEmpty || (!needs.empty()&&!needs[start])){++start;continue;}
  size_t end=start;while(end+1<topo.cells.size()&&topo.cells[end+1].kind!=ArcKind::kEmpty)++end;
  const double lo=topo.cells[start].r_lo,hi=topo.cells[end].r_hi;
  const Q vl=Q(lo)*lo,vh=Q(hi)*hi;
  // Expansion point.  D14 is held as monomials in v about v=0; when a band
  // sits far from the origin the terms c_k v^k cancel by many orders of
  // magnitude (e.g. images near the heavy lens's Einstein ring, v~1), so the
  // double Bernstein signs and the long-double Newton floor are swamped by
  // rounding.  Re-expand the band about its centre when that shrinks the term
  // magnitude sum over the band (sum_k |c_k| h^k vs sum_k |c_k| vh^k); the
  // shift is done in Interval<Q> and rounded outward, so the isolation stays
  // rigorous.  The Sturm and exact fallbacks below keep the original basis.
  const auto taylor_shift=[](auto p,const I& x){
   for(int i=0;i<p.degree;++i)for(int k=p.degree-1;k>=i;--k)p.c[k]=p.c[k]+x*p.c[k+1];return p;};
  const auto term_sum=[](const positive_detail::Poly<I>& p,double x){
   double sum=0,power=1;for(int k=0;k<=p.degree;++k){sum+=std::max(std::fabs(double(p.c[k].lo)),std::fabs(double(p.c[k].hi)))*power;power*=x;}return sum;};
  const auto outward_double=[](const I& x){
   double l=double(x.lo),h=double(x.hi);
   if(Q(l)>x.lo)l=std::nextafter(l,-INFINITY);if(Q(h)<x.hi)h=std::nextafter(h,INFINITY);
   return positive_detail::Interval<double>(l,h);};
  const Q vmid=(vl+vh)/2;
  auto dp_band=taylor_shift(dp,positive_detail::point<I>(vmid));
  const bool recentred=term_sum(dp_band,double((vh-vl)/2))<term_sum(dp,double(vh));
  const Q vc=recentred?vmid:Q(0);
  if(!recentred)dp_band=dp;
  positive_detail::Poly<positive_detail::Interval<double>> dp_band_double;dp_band_double.degree=dp_band.degree;
  for(int k=0;k<=dp_band.degree;++k)dp_band_double.c[k]=outward_double(dp_band.c[k]);
  const I tl=positive_detail::point<I>(vl)-positive_detail::point<I>(vc),th=positive_detail::point<I>(vh)-positive_detail::point<I>(vc);
  std::vector<Q> c_band(c.begin(),c.end());
  if(recentred){const int nn=int(c_band.size())-1;for(int i=0;i<nn;++i)for(int k=nn-1;k>=i;--k)c_band[k]+=vc*c_band[k+1];}
  // Descending copy for the complex pair Newton below (same expansion point).
  const std::vector<Q> descending_band(c_band.rbegin(),c_band.rend());
  const Cplx<Q> vc_c(vc,Q(0));
  const long double vc_ld=(long double)vc;
  auto jet_band=[&](Q v){Q t=v-vc;std::array<Q,4> j{};for(int k=int(c_band.size())-1;k>=0;--k){j[3]=j[3]*t+3*j[2];j[2]=j[2]*t+2*j[1];j[1]=j[1]*t+j[0];j[0]=j[0]*t+c_band[k];}return j;};
  auto approximate_jet_band=[&](long double v){long double t=v-vc_ld;std::array<long double,3> j{};long double norm=0;
   for(int k=int(c_band.size())-1;k>=0;--k){j[2]=j[2]*t+2*j[1];j[1]=j[1]*t+j[0];j[0]=j[0]*t+(long double)c_band[k];norm=norm*std::fabs(t)+std::fabs((long double)c_band[k]);}
   return std::make_pair(j,norm);};
  // Bernstein/Descartes exclusion: same-sign coefficients prove there
  // is no stationary root on the interval. One variation isolates one root;
  // multiple variations are bisected with de Casteljau, without dense sampling.
  auto isolate=[&](auto prototype){
  using J=decltype(prototype);
  const auto&d=[&]() -> const positive_detail::Poly<J>& {
   if constexpr(std::is_same_v<J,I>)return dp_band;else return dp_band_double;
  }();
  const J el=[&]{if constexpr(std::is_same_v<J,I>)return tl;else return outward_double(tl);}();
  const J eh=[&]{if constexpr(std::is_same_v<J,I>)return th;else return outward_double(th);}();
  bool complete=true;
  std::array<J,14> bern{};bern[0]=d.c[d.degree];int n=0;
  for(int k=d.degree-1;k>=0;--k){std::array<J,14> next{};
   using T=decltype(J{}.lo);J inv(positive_detail::down(T(1)/T(n+1)),positive_detail::up(T(1)/T(n+1)));
   for(int j=0;j<=n+1;++j){
    if(j<=n)next[j]=next[j]+bern[j]*el*J(double(n+1-j))*inv;
    if(j)next[j]=next[j]+bern[j-1]*eh*J(double(j))*inv;
    next[j]=next[j]+d.c[k];
   }bern=next;++n;
  }
  struct Bracket{Q l,h;std::array<J,14> c;int depth;};
  std::vector<Bracket> pending{{vl,vh,bern,0}};
  std::vector<Q> stationary_roots;int subdivisions=0;
  while(!pending.empty()&&subdivisions++<512){auto b=pending.back();pending.pop_back();
   int variations=0,last=0;bool uncertain=false;
   for(int k=0;k<=n;++k){int sign=b.c[k].sign();if(sign==2){uncertain=true;break;}if(!sign)continue;if(last&&last!=sign)++variations;last=sign;}
   if(uncertain){complete=false;break;}
   if(!variations)continue;
   if(!uncertain&&variations==1){
    long double l=(long double)b.l,h=(long double)b.h,v=(l+h)/2;auto jl=approximate_jet_band(l).first;
    for(int i=0;i<48;++i){auto evaluated=approximate_jet_band(v);auto j=evaluated.first;long double step=j[2]!=0?j[1]/j[2]:h-l;
     const long double floor=256*std::numeric_limits<long double>::epsilon()*evaluated.second/std::max(std::fabs(j[2]),1e-4900L);
     if(std::fabs(step)<=std::max(floor,1e-16L*std::max(1.L,std::fabs(v))))break;
     if((j[1]>0)==(jl[1]>0)){l=v;jl=j;}else h=v;
     long double next=v-step;v=next>l&&next<h?next:(l+h)/2;
    }
    Q refined=v;bool converged=false;
    for(int i=0;i<16;++i){auto j=jet_band(refined);if(j[2]==0)break;Q step=j[1]/j[2];if(fabsq(step)<1e-18Q*fmaxq(1,fabsq(refined))){converged=true;break;}Q next=refined-step;if(!(next>=b.l&&next<=b.h))break;refined=next;}
    if(converged)stationary_roots.push_back(refined);else complete=false;continue;
   }
   if(b.depth>=48){complete=false;break;}
   std::array<J,14> left{},right{},work=b.c;left[0]=work[0];right[n]=work[n];
   for(int k=1;k<=n;++k){for(int j=0;j<=n-k;++j)work[j]=(work[j]+work[j+1])*J(.5);left[k]=work[0];right[n-k]=work[n-k];}
   Q mid=(b.l+b.h)/2;pending.push_back({b.l,mid,left,b.depth+1});pending.push_back({mid,b.h,right,b.depth+1});
  }
  if(!pending.empty())complete=false;
  return std::make_pair(stationary_roots,complete);
  };
  auto isolated=isolate(positive_detail::Interval<double>{});
  if(!isolated.second) {
   if(!stationary)stationary.emplace(pf);
   isolated.second=stationary->inside(vl,vh,isolated.first);
  }
  if(!isolated.second)isolated=isolate(I{});
  if(!isolated.second){
   // Bernstein coefficients can straddle zero at a subdivision boundary.
   // Use signed Sturm variations as a bounded independent isolation fallback.
   if(!stationary_chain){
       stationary_chain.emplace();
       stationary_chain_ok=stationary_chain->build(dp);
       if(stationary_chain_ok) {
           // Enclose the proven chain's coefficients in binary64 once.
           // Only a definite sign variation can replace a binary128 evaluation.
           narrow_chain.size=stationary_chain->size;
           for(int i=0;i<narrow_chain.size;++i) {
               const auto& src=stationary_chain->s[i];
               auto& dst=narrow_chain.s[i];
               dst.degree=src.degree;
               for(int j=0;j<=src.degree;++j)dst.c[j]=outward_double(src.c[j]);
           }
       }
   }
   auto variation=[&](Q x,int side){return stationary_chain->variation(x,side,&narrow_chain);};
   if(stationary_chain_ok){
    struct SBracket{Q l,h;int vl,vh;};std::vector<SBracket> pending;
    int a=variation(vl,1),b=variation(vh,-1);
    bool ok=a>=b&&b>=0;if(ok)pending.push_back({vl,vh,a,b});
    std::vector<Q> roots;int steps=0;
    while(!pending.empty()&&steps++<512){auto bracket=pending.back();pending.pop_back();int n=bracket.vl-bracket.vh;if(!n)continue;
     if(n==1){Q l=bracket.l,h=bracket.h,v=(l+h)/2;auto jl=jet(l);bool found=false;
      for(int j=0;j<128;++j){auto z=jet(v);Q step=z[2]!=0?z[1]/z[2]:h-l;
       if(fabsq(step)<1e-18Q*fmaxq(1,fabsq(v)) || h-l<1e-20Q*fmaxq(1,fabsq(v))){found=true;break;}
       if((z[1]>0)==(jl[1]>0)){l=v;jl=z;}else h=v;Q next=v-step;v=next>l&&next<h?next:(l+h)/2;
      }if(found)roots.push_back(v);else ok=false;continue;
     }
     Q mid=(bracket.l+bracket.h)/2;int count=variation(mid,1);
     if(count<0||count>bracket.vl||count<bracket.vh){ok=false;break;}
     pending.push_back({bracket.l,mid,bracket.vl,count});pending.push_back({mid,bracket.h,count,bracket.vh});
    }
    if(!pending.empty())ok=false;if(ok)isolated={roots,true};
   }
  }
  if(!isolated.second){
   std::vector<Q> exact_roots;
   if(!exact_chain)exact_chain.emplace(pf);
   if(exact_stationary_roots(*exact_chain,lo,hi,exact_roots))isolated={std::move(exact_roots),true};
  }
  if(!isolated.second)completed=false;
  const auto&stationary_roots=isolated.first;
  for(Q v:stationary_roots){
   // Band basis: eta = 2 D/D'' is a small difference of large monomial terms.
   auto j=jet_band(v);if(j[2]==0)continue;
   const Q eta=2*j[0]/j[2];if(eta==0)continue;const Q b=sqrtq(fabsq(eta));
   // A real close pair may terminate exactly at the outer support boundary.
   // Admit only a binary64-sized enclosure there; the later interval and
   // Newton checks still have to certify the pair itself.
   const double edge_radius_tol=32*std::numeric_limits<double>::epsilon()*(1+std::fabs(hi));
   const Q edge_v_tol=Q(2*hi+edge_radius_tol)*edge_radius_tol;
   const Q pair_enclosure=2*b+edge_v_tol;
   const bool real_upper_candidate=eta<0 && v-b<=vh+edge_v_tol && v+b>=vh-pair_enclosure;
   const double lower_radius_tol=32*std::numeric_limits<double>::epsilon()*(1+std::fabs(lo));
   const Q lower_v_tol=Q(2*lo+lower_radius_tol)*lower_radius_tol;
   const bool real_lower_candidate=!fused_gradient::com_tangent_frame(pf.a,pf.rho) &&
       eta<0 && v+b>=vl-lower_v_tol && v-b<=vl+2*b+lower_v_tol;
   if(!((v-b>vl || real_lower_candidate) && (v+b<vh || real_upper_candidate))){continue;}
   int known=0;for(const auto&e:topo.events)if(e.physically_real){Q rr=Q(e.radius)+e.radius_lo;if(fabsq(rr*rr-v)<2*b)++known;}
   if(known>=2){continue;}
   // Rouche: the quadratic term dominates all other Taylor terms on
   // |z-v|=2*b. Interval coefficients bound the original exact dyadic input.
   // This proves exactly two discriminant roots in the disk, and rejects
   // clusters where the quadratic normal form is not locally isolated.
   std::array<I,15> shifted{};int nd=0;shifted[0]=polynomial.c[polynomial.degree];
   for(int k=polynomial.degree-1;k>=0;--k){shifted[nd+1]=shifted[nd];for(int j=nd;j>0;--j)shifted[j]=shifted[j]*I(v)+shifted[j-1];shifted[0]=shifted[0]*I(v)+polynomial.c[k];++nd;}
   I radius(2*b),power(1),remainder{};Q main_lower=0;
   for(int k=0;k<=nd;++k){I term=shifted[k]*power;
    if(k==2)main_lower=term.lo>0?term.lo:term.hi<0?-term.hi:0;
    else remainder=remainder+I(0,fmaxq(fabsq(term.lo),fabsq(term.hi)));
    power=power*radius;
   }
   if(!(main_lower>remainder.hi)){continue;}
   Cplx<Q> z[2]={eta>0?Cplx<Q>(v,b):Cplx<Q>(v-b,0),eta>0?Cplx<Q>(v,-b):Cplx<Q>(v+b,0)};
   bool good=true;
   for(auto&root:z){bool converged=false;for(int i=0;i<24;++i){auto f=poly_eval_c(descending_band.data(),degree,root-vc_c),df=polyder_eval_c(descending_band.data(),degree,root-vc_c);if(cabs2(df)==0)break;auto step=f/df;root=root-step;
     if(cabs(step)<1e-23Q*fmaxq(1,cabs(root))){converged=true;break;}}
    const bool inside=root.re>vl&&root.re<vh;
    const bool enclosed_upper=eta<0&&root.re>=vh-edge_v_tol&&root.re<=vh+edge_v_tol;
    const bool enclosed_lower=real_lower_candidate&&root.re>=vl-lower_v_tol&&root.re<=vl+lower_v_tol;
    good=good&&converged&&(inside||enclosed_upper||enclosed_lower);
   }
   if(!good){continue;}
   auto sqrtc=[](Cplx<Q> z){Q re=sqrtq((cabs(z)+z.re)/2);return Cplx<Q>(re,z.im/(2*re));};
   auto a=sqrtc(z[0]),broot=sqrtc(z[1]);Pair pair;pair.real=eta<0;
   pair.center=double((a.re+broot.re)/2);pair.scale=pair.real?double(fabsq(a.re-broot.re)/2):double(fabsq(a.im));
   pair.left=double(fminq(a.re,broot.re));pair.right=double(fmaxq(a.re,broot.re));pair.band_lo=lo;pair.band_hi=hi;
   pair.upper_edge=pair.real&&std::fabs(pair.right-hi)<=edge_radius_tol;
   pair.lower_edge=pair.real&&real_lower_candidate&&std::fabs(pair.left-lo)<=lower_radius_tol;
   if(pair.real&&!(pair.left<pair.right)){completed=false;continue;}
   if(!(pair.scale>0&&pair.scale<.5*(hi-lo)))continue;
   // The Newton roots must retain the proposed real/conjugate pair structure.
   if(pair.real && (fabsq(a.im)>1e-20Q || fabsq(broot.im)>1e-20Q))continue;
   if(!pair.real && (fabsq(a.re-broot.re)>1e-18Q || fabsq(a.im+broot.im)>1e-18Q))continue;
   bool duplicate=false;for(auto old:out)if(std::fabs(old.center-pair.center)<1e-12*(1+pair.center))duplicate=true;
   if(!duplicate)out.push_back(pair);
  }
  start=end+1;
 }
 if(!out.empty())++screen_stats.special_epochs;
 if(complete_out)*complete_out=completed;
 std::sort(out.begin(),out.end(),[](auto a,auto b){return a.center<b.center;});return out;
}
inline thread_local const std::vector<Pair>* active=nullptr;
struct Scope {const std::vector<Pair>* previous;explicit Scope(const std::vector<Pair>&p):previous(active){active=&p;}~Scope(){active=previous;}};
}
