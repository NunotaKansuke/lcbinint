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
inline Proof prove(const Box&b,const SourceRectangle&p) {
    auto f=physical(I(b.rlo,b.rhi),I(b.tlo,b.thi),p,b.reciprocal);
    if(!f)return {};
    if(std::abs(f->v.sign())==1 || std::abs(f->t.sign())==1)return {1,{},{}};
    const double rm=b.rlo+(b.rhi-b.rlo)*.5,tm=b.tlo+(b.thi-b.tlo)*.5;
    auto fm=physical(I(rm),I(tm),p,b.reciprocal);if(!fm)return {};
    return proof_from_jets(b,*f,*fm);
}
}
// Completeness is a cover, not a claim that every seed contains one event.
// Rejected boxes are empty uniformly over the source rectangle; all other
// boxes survive for current-source refinement. No flux value is cached.
class EventFamily {
    EventCoverage coverage_;
public:
    int boxes=0;
    bool contains(const Geometry&p)const {return coverage_.contains(p);}
    const EventCoverage& coverage()const{return coverage_;}
    bool build(const Geometry&p,double half,int budget=768) {
        using namespace family_detail;
        coverage_={};boxes=0;
        if(!(half>0) || !std::isfinite(half) || budget<1 || !angular_detail::enclosure::environment_ok())return false;
        SourceRectangle family(p,half);
        if(!std::isfinite(family.X.lo+family.X.hi+family.Y.lo+family.Y.hi))return false;
        const double W=std::hypot(magnitude(family.X),magnitude(family.Y))+p.rho;
        auto domain=radial_domain(p,W);if(!domain)return false;
        coverage_.geometry={p.m1,p.m2,p.a,p.bx,p.by};coverage_.X=family.X;coverage_.Y=family.Y;coverage_.rho=p.rho;
        coverage_.rmin=domain->first;coverage_.rmax=domain->second;
        struct Node{Box box;surface_detail::Tensor tensor;};
        std::deque<Node> pending;
        const double source_error=std::hypot(magnitude(family.X-I(p.X)),magnitude(family.Y-I(p.Y)));
        const PhysicalExclusionData physical_data(p,source_error+64*std::numeric_limits<double>::epsilon()*(1+source_error));
        auto base=surface_detail::radial_base(domain->first,domain->second,family);
        for(bool chart:{false,true})pending.push_back({{domain->first,domain->second,-1,1,chart},surface_detail::angular_chart(base,chart)});
        while(!pending.empty() && boxes<budget) {
            auto node=std::move(pending.front());pending.pop_front();const auto b=node.box;++boxes;
            if(physical_exclusion(b,p,&physical_data))continue;
            auto proof=prove_surface(b,node.tensor,p);
            if(proof.kind==1)continue;
            const double rw=(b.rhi-b.rlo)/(1+b.rhi),tw=b.thi-b.tlo;
            if(proof.kind==0 && rw<.05 && tw<.2)proof=family_detail::prove(b,family);
            if(proof.kind==1)continue;
            if(rw<.01 && tw<.05) {coverage_.regions.push_back(b);continue;}
            if(4*rw>tw) {
                const double mid=b.rlo+(b.rhi-b.rlo)*.5;
                auto halves=surface_detail::split(node.tensor,0,surface_detail::fraction(mid,b.rlo,b.rhi));
                pending.push_back({{b.rlo,mid,b.tlo,b.thi,b.reciprocal},std::move(halves.first)});
                pending.push_back({{mid,b.rhi,b.tlo,b.thi,b.reciprocal},std::move(halves.second)});
            } else {
                double mid=b.tlo+(b.thi-b.tlo)*.5;if(mid==0)mid=b.tlo+(b.thi-b.tlo)*.4375;
                auto halves=surface_detail::split(node.tensor,1,surface_detail::fraction(mid,b.tlo,b.thi));
                pending.push_back({{b.rlo,b.rhi,b.tlo,mid,b.reciprocal},std::move(halves.first)});
                pending.push_back({{b.rlo,b.rhi,mid,b.thi,b.reciprocal},std::move(halves.second)});
            }
        }
        // Budget exhaustion keeps the unexplored frontier, preserving every
        // exclusion proof already obtained instead of restarting globally.
        for(const auto& node:pending)coverage_.regions.push_back(node.box);
        // Merge neighbouring candidate rectangles. A bounding rectangle is
        // a superset of their union, so merging can only add refinement work.
        auto& regions=coverage_.regions;
        std::vector<double> original_area;
        for(auto b:regions)original_area.push_back((b.rhi-b.rlo)*(b.thi-b.tlo));
        bool merged=true;
        while(merged) {
            merged=false;
            for(std::size_t i=0;i<regions.size();++i)for(std::size_t j=i+1;j<regions.size();) {
                auto&a=regions[i];const auto b=regions[j];
                Box joined{std::min(a.rlo,b.rlo),std::max(a.rhi,b.rhi),std::min(a.tlo,b.tlo),std::max(a.thi,b.thi),a.reciprocal};
                const double area=(joined.rhi-joined.rlo)*(joined.thi-joined.tlo);
                if(a.reciprocal==b.reciprocal && area<=1.25*(original_area[i]+original_area[j])) {
                    a=joined;original_area[i]+=original_area[j];
                    regions[j]=regions.back();regions.pop_back();original_area[j]=original_area.back();original_area.pop_back();
                    j=i+1;merged=true;
                } else ++j;
            }
        }
        coverage_.completed=true;return true;
    }
    RadialEventPlan plan(const Geometry&p,double tolerance,int budget=1000000)const {
        return radial_event_plan(p,budget,tolerance,&coverage_);
    }
};
}
