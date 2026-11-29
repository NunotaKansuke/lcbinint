#pragma once
#include "radial_events.hpp"
namespace lcbinint::algebraic_boundary::triple {
namespace family_detail {
using namespace event_detail;
struct SourceRectangle:Geometry {
    I X,Y,rho;
    SourceRectangle(const Geometry& p,double half):Geometry(p),
        X(interval_detail::down(p.X-half),interval_detail::up(p.X+half)),
        Y(interval_detail::down(p.Y-half),interval_detail::up(p.Y+half)),rho(p.rho){}
};
inline bool contains(const Box&a,const Box&b) {
    return a.reciprocal==b.reciprocal && a.rlo<=b.rlo && a.rhi>=b.rhi && a.tlo<=b.tlo && a.thi>=b.thi;
}
inline Proof prove(const Box&b,const SourceRectangle&p) {
    auto f=physical(I(b.rlo,b.rhi),I(b.tlo,b.thi),p,b.reciprocal);
    if(!f)return {};
    if(std::abs(f->v.sign())==1 || std::abs(f->t.sign())==1)return {1,{},{}};
    const double rm=b.rlo+(b.rhi-b.rlo)*.5,tm=b.tlo+(b.thi-b.tlo)*.5;
    auto fm=physical(I(rm),I(tm),p,b.reciprocal);if(!fm)return {};
    return proof_from_jets(b,*f,*fm);
}
}
// A completed certificate encloses all stationary events for EVERY source
// in a rectangle, at exactly one lens geometry and source radius. It stores
// coarse root neighbourhoods, never magnifications or quadrature samples.
class EventFamily {
    std::optional<family_detail::SourceRectangle> family_;
    std::vector<event_detail::Box> events_;
    double rmin_=0,rmax_=0;
public:
    int boxes=0;
    bool contains(const Geometry&p)const {
        if(!family_ || !angular_detail::enclosure::environment_ok())return false;
        const auto&f=*family_;
        return p.m1==f.m1 && p.m2==f.m2 && p.a==f.a && p.bx==f.bx && p.by==f.by &&
            p.rho==f.rho.lo && p.X>=f.X.lo && p.X<=f.X.hi && p.Y>=f.Y.lo && p.Y<=f.Y.hi;
    }
    bool build(const Geometry&p,double half,int budget=2048,const RadialEventPlan* seeds=nullptr) {
        using namespace family_detail;
        family_.reset();events_.clear();boxes=0;
        if(!(half>0) || !std::isfinite(half) || !angular_detail::enclosure::environment_ok())return false;
        SourceRectangle family(p,half);
        const double W=std::hypot(magnitude(family.X),magnitude(family.Y))+p.rho;
        auto domain=radial_domain(p,W);if(!domain)return false;
        rmin_=domain->first;rmax_=domain->second;
        struct Node{Box box;surface_detail::Tensor tensor;};
        std::vector<Node> pending;std::vector<Box> covered;
        auto cover=[&](Box box){
            covered.push_back(box);
            if(box.tlo>0 || box.thi<0) {
                const double lo=interval_detail::up(-1/box.tlo),hi=interval_detail::down(-1/box.thi);
                if(hi>lo)covered.push_back({box.rlo,box.rhi,lo,hi,!box.reciprocal});
            }
        };
        if(seeds && seeds->completed)for(auto seed:seeds->events) {
            const double r=seed.radius,t=seed.coordinate;
            auto f=physical(r,t,p,seed.reciprocal);
            auto range=physical(I(r),I(t),family,seed.reciprocal);
            if(!f || !range)return false;
            const double det=f->r*f->tt-f->t*f->rt;if(det==0 || !std::isfinite(det))return false;
            const I dr=(I(f->tt)*range->v-I(f->t)*range->t)*I(1/det);
            const I dt=(I(-f->rt)*range->v+I(f->r)*range->t)*I(1/det);
            const double eps=std::numeric_limits<double>::epsilon();
            double rw=1.5*magnitude(dr)+128*eps*(1+r),tw=1.5*magnitude(dt)+128*eps*(1+std::abs(t));
            bool certified=false;
            for(int attempt=0;attempt<4;++attempt,rw*=1.5,tw*=1.5) {
                Box region{std::max(rmin_,r-rw),std::min(rmax_,r+rw),t-tw,t+tw,seed.reciprocal};
                if(family_detail::prove(region,family).kind==2) {
                    events_.push_back(region);cover(region);certified=true;break;
                }
            }
            if(!certified)return false;
        }
        auto base=surface_detail::radial_base(rmin_,rmax_,family);
        for(bool chart:{false,true})pending.push_back({{rmin_,rmax_,-1,1,chart},surface_detail::angular_chart(base,chart)});
        while(!pending.empty()) {
            auto node=std::move(pending.back());pending.pop_back();const auto b=node.box;
            if(++boxes>budget)return false;
            if(std::any_of(covered.begin(),covered.end(),[&](auto a){return contains_box(a,b);}))continue;
            auto proof=prove_surface(b,node.tensor,p);Box region=b;
            if(proof.kind==1)continue;
            const Box* removal=nullptr;double area=0;
            for(const auto& old:covered)if(old.reciprocal==b.reciprocal) {
                const double rw=std::min(old.rhi,b.rhi)-std::max(old.rlo,b.rlo),tw=std::min(old.thi,b.thi)-std::max(old.tlo,b.tlo);
                if(rw>0 && tw>0 && rw*tw>area){area=rw*tw;removal=&old;}
            }
            if(removal) {
                const double rl=std::max(b.rlo,removal->rlo),rh=std::min(b.rhi,removal->rhi);
                const double tl=std::max(b.tlo,removal->tlo),th=std::min(b.thi,removal->thi);
                for(auto child:std::array<Box,4>{{{b.rlo,rl,b.tlo,b.thi,b.reciprocal},{rh,b.rhi,b.tlo,b.thi,b.reciprocal},
                    {rl,rh,b.tlo,tl,b.reciprocal},{rl,rh,th,b.thi,b.reciprocal}}}) {
                    if(!(child.rhi>child.rlo && child.thi>child.tlo))continue;
                    auto tensor=surface_detail::restrict(node.tensor,b.rlo,b.rhi,b.tlo,b.thi,child.rlo,child.rhi,child.tlo,child.thi);
                    pending.push_back({child,std::move(tensor)});
                }
                continue;
            }
            if(proof.kind==0 && b.rhi-b.rlo<.02*(1+b.rhi) && b.thi-b.tlo<.05)proof=family_detail::prove(b,family);
            if(proof.kind==0 && b.rhi-b.rlo<.02*(1+b.rhi) && b.thi-b.tlo<.05 && (b.tlo==-1 || b.thi==1)) {
                const double dr=.5*(b.rhi-b.rlo),dt=.5*(b.thi-b.tlo);
                Box bigger{std::max(rmin_,b.rlo-dr),std::min(rmax_,b.rhi+dr),b.tlo-dt,b.thi+dt,b.reciprocal};
                auto q=family_detail::prove(bigger,family);
                if(q.kind!=0){proof=q;region=bigger;}
            }
            if(proof.kind==1)continue;
            if(proof.kind==2) {
                if(seeds)return false; // an extra event would contradict the seed plan at its own source
                Box root{proof.r.lo,proof.r.hi,proof.t.lo,proof.t.hi,b.reciprocal};
                bool duplicate=std::any_of(covered.begin(),covered.end(),[&](auto a){return contains_box(a,root);});
                if(!duplicate)for(auto old:events_)if(old.reciprocal==root.reciprocal && old.rlo<=root.rhi && old.rhi>=root.rlo && old.tlo<=root.thi && old.thi>=root.tlo) {
                    Box joined{std::min(old.rlo,root.rlo),std::max(old.rhi,root.rhi),std::min(old.tlo,root.tlo),std::max(old.thi,root.thi),root.reciprocal};
                    if(family_detail::prove(joined,family).kind==2){duplicate=true;break;}
                }
                if(!duplicate)events_.push_back(region);
                cover(region);continue;
            }
            const double rw=(b.rhi-b.rlo)/(1+b.rhi),tw=b.thi-b.tlo;
            if(std::min(rw,tw)<1e-10)return false;
            if(4*rw>tw) {
                const double mid=b.rlo+(b.rhi-b.rlo)*.5;
                auto halves=surface_detail::split(node.tensor,0,surface_detail::fraction(mid,b.rlo,b.rhi));
                pending.push_back({{mid,b.rhi,b.tlo,b.thi,b.reciprocal},std::move(halves.second)});
                pending.push_back({{b.rlo,mid,b.tlo,b.thi,b.reciprocal},std::move(halves.first)});
            } else {
                double mid=b.tlo+(b.thi-b.tlo)*.5;if(mid==0)mid=b.tlo+(b.thi-b.tlo)*.4375;
                auto halves=surface_detail::split(node.tensor,1,surface_detail::fraction(mid,b.tlo,b.thi));
                pending.push_back({{b.rlo,b.rhi,mid,b.thi,b.reciprocal},std::move(halves.second)});
                pending.push_back({{b.rlo,b.rhi,b.tlo,mid,b.reciprocal},std::move(halves.first)});
            }
        }
        if(events_.empty())return false;
        family_=family;return true;
    }
    RadialEventPlan plan(const Geometry&p,double tolerance,int budget=1000000)const {
        using namespace family_detail;
        RadialEventPlan out;out.identity={p.X,p.Y,p.rho,p.m1,p.m2,p.a,p.bx,p.by};
        out.reason="event_family_unavailable";
        if(!contains(p))return out;
        out.rmin=rmin_;out.rmax=rmax_;
        for(const auto&b:events_) {
            if(++out.boxes>budget){out.reason="event_box_budget";return out;}
            double r=b.rlo+(b.rhi-b.rlo)*.5,t=b.tlo+(b.thi-b.tlo)*.5;
            for(int i=0;i<16;++i) {
                auto f=physical(r,t,p,b.reciprocal);if(!f)break;
                const double det=f->r*f->tt-f->t*f->rt;if(det==0 || !std::isfinite(det))break;
                const double dr=(-f->v*f->tt+f->t*f->t)/det,dt=(-f->r*f->t+f->rt*f->v)/det;
                if(!(r+dr>b.rlo && r+dr<b.rhi && t+dt>b.tlo && t+dt<b.thi))break;
                r+=dr;t+=dt;
                if(std::abs(dr)+std::abs(dt)<16*std::numeric_limits<double>::epsilon()*(1+r+std::abs(t)))break;
            }
            const double eps=std::numeric_limits<double>::epsilon();
            const double goal=tolerance>0?tolerance*p.rho*p.rho/(1024*(1+r)):0;
            const double dr=std::max(goal,64*eps*(1+r)),dt=std::max(goal,64*eps*(1+std::abs(t)));
            const Box tiny{std::max(b.rlo,r-dr),std::min(b.rhi,r+dr),std::max(b.tlo,t-dt),std::min(b.thi,t+dt),b.reciprocal};
            auto fine=prove_physical(tiny,p);
            RadialEvent event{r,t,b.rlo,b.rhi,b.reciprocal,b.tlo,b.thi};
            if(fine.kind==2){event={r,t,fine.r.lo,fine.r.hi,b.reciprocal,fine.t.lo,fine.t.hi};++out.double_refinements;}
            else if(refine_event_center(event,p))++out.quad_refinements;
            else {out.reason="event_family_refinement";return out;}
            out.events.push_back(event);
        }
        std::sort(out.events.begin(),out.events.end(),[](auto a,auto b){return a.radius<b.radius;});
        out.completed=true;out.reason="certified_event_family";return out;
    }
private:
    static bool contains_box(const event_detail::Box&a,const event_detail::Box&b){return family_detail::contains(a,b);}
};
}
