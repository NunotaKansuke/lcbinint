#pragma once

// Research front end: seed-anchored radial marching, local angular topology,
// and the existing adaptive angular/Fejer kernel. No D14 enumeration.
// A successful quadrature is NOT a proof of radial-support completeness.
#include "lcbinint/magnification/algebraic_boundary/tangent/adaptive_epoch.hpp"
#include "lcbinint/magnification/algebraic_boundary/tangent/seeded_boundary_events.hpp"
#include "lcbinint/magnification/algebraic_boundary/tangent/quartic_fast_count.hpp"
#include <complex>
#include "lcbinint/magnification/algebraic_boundary/radial_support_plan_types.hpp"
#include "geometry.hpp"

namespace lcbinint::algebraic_boundary::tangent {
namespace seeded_frontier_detail {
inline int physical_crossing_count(double radius,const PrimaryFrame& frame) {
    const auto quantities=local_fold_quantities<__float128>((__float128)radius,0,frame);
    std::array<__float128,5> coefficients{{quantities.P,quantities.Pt,
        quantities.Ptt/2,quantities.Psss/6,quantities.Pssss/24}};
    __float128 scale=0;
    for(const auto value:coefficients)scale=std::max(scale,fabsq(value));
    if(!(scale>0))return -1;
    for(auto& value:coefficients)value/=scale;
    if(coefficients[4]==0)
        coefficients={coefficients[4],-coefficients[3],coefficients[2],-coefficients[1],coefficients[0]};
    const auto physical=quartic_sturm_detail::count_chain(coefficients);
    return quartic_sturm_detail::stable(physical,2) && physical.count>=0 &&
        !(physical.count&1)?physical.count:-1;
}
// Keep only new sample witnesses. An in-place sample correction is noticed
// whenever its radius or certified count changes. Invalid samples remain
// eligible on a later pass; the union is identical to repeated collection.
struct SampleWitnessCollector {
    std::vector<std::pair<double,int>> seen;
    void append(const std::vector<AdaptiveSample>& samples,
                std::vector<std::pair<double,int>>& probes) {
        seen.resize(samples.size(),{0.0,std::numeric_limits<int>::min()});
        for(std::size_t j=0;j<samples.size();++j) {
            const auto& sample=samples[j];
            if(!sample.reliable || sample.local_crossings==-1)continue;
            const std::pair<double,int> witness{sample.R,sample.local_crossings};
            if(witness!=seen[j]) {probes.push_back(witness);seen[j]=witness;}
        }
    }
};
inline void sort_unique_probes(std::vector<std::pair<double,int>>& probes,
                              std::size_t& sorted_prefix) {
    auto middle=probes.begin()+static_cast<std::ptrdiff_t>(sorted_prefix);
    std::sort(middle,probes.end());
    if(sorted_prefix && middle!=probes.end())
        std::inplace_merge(probes.begin(),middle,probes.end());
    probes.erase(std::unique(probes.begin(),probes.end()),probes.end());
    sorted_prefix=probes.size();
}
}

struct SeededFrontierStats {
    int seeds=0,skipped_seeds=0,radius_probes=0,bands=0;
    int image_start_attempts=0,image_start_accepted=0;
    int invariant_count_probes=0,sturm_count_probes=0;
    double planning_ms=0,integration_ms=0;
#ifdef BOUNDARY_FRONTIER_COST_PROFILE
    double physical_ms=0,estimator_ms=0,scheduler_ms=0,setup_ms=0;
    double setup_event_ms=0,setup_panel_ms=0,allocation_ms=0;
    std::size_t allocation_count=0;
    std::size_t integration_calls=0;
#endif
    bool discovery_completed=false,coverage_certified=false;
    bool isolated_real_edge_pair=false;
    int local_repairs=0;
    std::size_t retained_nodes=0;
    std::size_t evaluated_nodes=0;
    const char* reason="not_started";
};
struct SeededFrontierResult {
    AdaptiveResult integral;
    SeededFrontierStats frontier;
    TopologyResult topology;
    std::vector<geometry_experiment::Pair> edge_pairs;
    bool edge_pair_replay_completed=false;
    bool edge_pair_replay_failed=false;
};

inline SeededFrontierResult epoch_seeded_radial_frontier(
    const LensParams& p,double u,const std::vector<Cplx<double>>& seeds,
    const AdaptiveConfig& cfg,AdaptiveWorkspace& workspace,
    bool midpoint_split=false,
    const ::lcbinint::algebraic_boundary::RadialSupportPlan* support_plan=nullptr,
    bool precise_events=false,
    const std::vector<geometry_experiment::Pair>* inherited_edge_pairs=nullptr,
    bool allow_deferred_replay=true) {
    SeededFrontierResult out;
    const auto* radial_bands=support_plan && support_plan->completed?&support_plan->brackets:nullptr;
    const auto start=adaptive_detail::Clock::now();
    const auto policy=cfg.effective_gradient_policy();
    if(!adaptive_detail::valid_epoch_config(p,u,cfg) || seeds.empty()) {
        out.frontier.reason="invalid_config";
        workspace.reset();out.integral=adaptive_detail::failure_result(
            AdaptiveStop::InvalidConfig,policy);return out;
    }
    if(cfg.require_bound) {
        out.frontier.reason="bound_unavailable";
        workspace.reset();out.integral=adaptive_detail::failure_result(
            AdaptiveStop::BoundUnavailable,policy);return out;
    }
    const auto pf=PrimaryFrame::from(p);
    auto stable_coeff=[&](double R,bool reciprocal=false) {
#ifdef BOUNDARY_FRONTIER_LEGACY_PROBE_COEFFICIENTS
        const auto f=local_fold_quantities<long double>((long double)R,0.L,pf,reciprocal);
        return std::array<double,5>{(double)f.P,(double)f.Pt,(double)(f.Ptt/2),
            (double)(f.Psss/6),(double)(f.Pssss/24)};
#else
        // Count-only probes need the coefficients, not radial derivatives
        // or the angular derivative jet at zero. Keep extended arithmetic.
        const long double r=R,a=pf.a,m=pf.m0,X=pf.X,Y=pf.Y,rho=pf.rho;
        const long double r2=r*r,n0r=-X*r2,n0i=-Y*r2;
        const long double n1r=r*(r2-1.L+a*X),n1i=r*a*Y,n2r=a*(m-r2);
        const long double c0r=n0r+n1r+n2r,c0i=n0i+n1i;
        const long double c1r=2.L*n0i,c1i=2.L*(n2r-n0r);
        const long double c2r=n1r-n0r-n2r,c2i=n1i-n0i;
        const long double k=rho*rho*r2,bm=(r-a)*(r-a),bp=(r+a)*(r+a);
        std::array<double,5> c{{
            (double)(k*bm-(c0r*c0r+c0i*c0i)),
            (double)(-2.L*(c0r*c1r+c0i*c1i)),
            (double)(k*(bm+bp)-(c1r*c1r+c1i*c1i)-2.L*(c0r*c2r+c0i*c2i)),
            (double)(-2.L*(c1r*c2r+c1i*c2i)),
            (double)(k*bp-(c2r*c2r+c2i*c2i))}};
        if(reciprocal)return std::array<double,5>{c[4],-c[3],c[2],-c[1],c[0]};
        return c;
#endif
    };
    struct ImageStart {double radius; Cplx<double> image;};
    std::vector<ImageStart> image_starts;
    image_starts.reserve(seeds.size());
    std::vector<double> radii;
    for(const auto& z:seeds) {
        const double r=std::hypot(z.re,z.im);
        if(r>0 && std::isfinite(r)) {
            radii.push_back(r);
            image_starts.push_back({r,z});
        }
    }
    if(radial_bands)radii=support_plan->radii;
    std::sort(radii.begin(),radii.end());
    radii.erase(std::unique(radii.begin(),radii.end()),radii.end());
    out.frontier.seeds=static_cast<int>(radii.size());
    std::vector<std::pair<double,int>> probes;
    std::size_t sorted_probe_prefix=0;
    seeded_frontier_detail::SampleWitnessCollector sample_witnesses;
    auto has_image=[&](double R) {
        V2ProfileTimer timer(&V2Profile::frontier_count_ms);
        ++out.frontier.radius_probes;
        if(!(R>0))return 0;
        if(radial_bands && support_plan->radii.size()==support_plan->crossings.size()) {
            const auto known=std::lower_bound(support_plan->radii.begin(),support_plan->radii.end(),R);
            if(known!=support_plan->radii.end() && *known==R) {
                const int crossings=support_plan->crossings[known-support_plan->radii.begin()];
                if(crossings==0 || crossings==2 || crossings==4 || crossings==-2) {
                    probes.emplace_back(R,crossings);
                    return crossings==0?0:1;
                }
            }
        }
        bool direct=false;
        const int count=precise_events
            ?seeded_frontier_detail::physical_crossing_count(R,pf)
            :boundary_quartic_count(stable_coeff(R),&direct);
        if(direct)++out.frontier.invariant_count_probes;
        else ++out.frontier.sturm_count_probes;
        if(count<0)return -1;
        const bool full=count==0 && phi_lens(R,.371,pf)>0;
        probes.emplace_back(R,full?-2:count);
        return count>0 || full ? 1:0;
    };
    auto march=[&](double r,double initial_step,int direction,double& edge,
                   double& exterior,double& refined_exterior) {
#ifdef BOUNDARY_FRONTIER_COST_PROFILE
        V2ProfileTimer march_timer(&V2Profile::frontier_march_ms);
#endif
        double step=std::max(1e-14*(1+r),initial_step),active=r;
        for(int i=0;i<128;++i) {
            const double candidate=std::max(0.,active+direction*step);
            const int state=has_image(candidate);
            if(state<0)return false;
            if(state==0) {
                double inside=active,outside=candidate;
                for(int j=0;j<12;++j) {
                    double mid=.5*(inside+outside);int m=has_image(mid);
                    if(m<0)return false;
                    if(m)inside=mid;else outside=mid;
                }
                // Retain the original sign-changing bracket. Near an
                // ill-conditioned fold, coefficient rounding can shift the
                // final boolean bisection relative to the lens-map Newton.
                edge=inside;exterior=candidate;refined_exterior=outside;return true;
            }
            active=candidate;step*=2.;
        }
        return false;
    };
    struct Band {double r_lo,r_hi,outer_lo,outer_hi,near_outer_lo,near_outer_hi;};
    std::vector<Band> bands;
    if(radial_bands && !radial_bands->empty()) {
        for(std::size_t i=0;i<support_plan->radii.size();++i)
            probes.emplace_back(support_plan->radii[i],support_plan->crossings[i]);
        for(const auto& b:*radial_bands) {
            // Exact radial isolation supplies one empty witness beyond each
            // exterior fold. Keep the count witnesses for local event repair.
            const int lo=has_image(b[0]),hi=has_image(b[1]);
            const int outer_lo=has_image(b[2]),outer_hi=has_image(b[3]);
            if(lo!=1 || hi!=1 || outer_lo!=0 || outer_hi!=0) {
                out.integral=adaptive_detail::failure_result(AdaptiveStop::TopologyUnresolved,policy); return out;
            }
            bands.push_back({b[0],b[1],b[2],b[3],b[2],b[3]});
        }
    } else for(double r:radii) {
        // Radial overlap is not image-component connectivity. Even a seed
        // whose band was visited contributes its cheap topology witness;
        // only the duplicate outward/inward march is skipped.
        const int state=has_image(r);
        bool covered=false;
        for(const auto& b:bands)if(r>=b.r_lo && r<=b.r_hi){covered=true;break;}
        if(covered){++out.frontier.skipped_seeds;continue;}
        if(state!=1) {
            out.frontier.reason="seed_radius_unresolved";
            out.integral=adaptive_detail::failure_result(AdaptiveStop::TopologyUnresolved,policy);
            return out;
        }
        double lo=r,hi=r,outer_lo=r,outer_hi=r,near_outer_lo=r,near_outer_hi=r;
        double initial_step=pf.rho;
        for(const auto& start:image_starts)if(start.radius==r) {
            const auto& z=start.image;
            const std::complex<double> image(z.re,z.im),e=image/r;
            const auto kappa=pf.m0/(image*image)+(1-pf.m0)/
                ((image-pf.a)*(image-pf.a));
            const double motion=std::abs(e+std::conj(kappa)*std::conj(e));
            if(motion>0 && std::isfinite(motion))initial_step=std::min(initial_step,.5*pf.rho/motion);
        }
        // Only outer support edges are refined. Interior notches are legal:
        // the angular kernel returns zero locally instead of a solidity scan.
        if(!march(r,initial_step,-1,lo,outer_lo,near_outer_lo) ||
           !march(r,initial_step,+1,hi,outer_hi,near_outer_hi) || !(hi>lo)) {
            out.frontier.reason="radial_march_unresolved";
            out.integral=adaptive_detail::failure_result(AdaptiveStop::TopologyUnresolved,policy);
            return out;
        }
        bands.push_back({lo,hi,outer_lo,outer_hi,near_outer_lo,near_outer_hi});
    }
    std::sort(bands.begin(),bands.end(),[](auto a,auto b){return a.r_lo<b.r_lo;});
    std::vector<Band> merged;
    for(auto b:bands) {
        if(merged.empty() || b.r_lo>merged.back().r_hi)merged.push_back(b);
        else if(b.r_hi>merged.back().r_hi) {
            merged.back().r_hi=b.r_hi;merged.back().outer_hi=b.outer_hi;
            merged.back().near_outer_hi=b.near_outer_hi;
        }
    }
    // These are quadrature anchors, not component-connectivity assertions.
    auto& topo=out.topology;
    const double image_radius_bound=pf.a+std::hypot(pf.X,pf.Y)+pf.rho+2.;
    auto local_event=[&](double R,double lo,double hi,RadialEvent& event,bool image_start_only=false) {
        V2ProfileTimer timer(&V2Profile::frontier_event_ms);
        bool found=false;double nearest=std::numeric_limits<double>::infinity();
        std::vector<std::pair<double,bool>> proposals;
        auto attempt=[&](double coordinate,bool reciprocal,bool high_precision=false) {
            if(!std::isfinite(coordinate))return false;
            if(!high_precision && !image_start_only)proposals.emplace_back(coordinate,reciprocal);
            RadialEvent candidate;
            if(!high_precision) {
                if(!seeded_boundary_detail::fold(R,coordinate,reciprocal,pf,
                    image_radius_bound,candidate))return false;
                if(precise_events) {
                __float128 refined_radius=(__float128)candidate.radius+candidate.radius_lo;
                __float128 refined_coordinate=reciprocal?candidate.fold_u_seed:candidate.fold_t_seed;
                double residual=0,step=0;
                const bool refined=reciprocal
                    ? adaptive_detail::coupled_fold_newton<__float128,true>(refined_radius,refined_coordinate,pf,24,1e-28,1e-24,nullptr,&residual,&step)
                    : adaptive_detail::coupled_fold_newton<__float128,false>(refined_radius,refined_coordinate,pf,24,1e-28,1e-24,nullptr,&residual,&step);
                if(refined || (refined_radius>0 && adaptive_detail::event_finite(refined_radius) &&
                   adaptive_detail::event_finite(refined_coordinate) && residual<=1e-24)) {
                    adaptive_detail::EventLocation location;
                    adaptive_detail::store_refined_radius(location,refined_radius,step,2,refined);
                    candidate.radius=location.radius;candidate.radius_lo=location.radius_lo;
                    candidate.radius_uncertainty=location.uncertainty;candidate.precision_tier=2;
                    if(reciprocal)candidate.fold_u_seed=(double)refined_coordinate;
                    else candidate.fold_t_seed=(double)refined_coordinate;
                }
                }
            } else {
                __float128 rr=R,tt=coordinate;double residual=0,step=0;int iterations=0;
                const bool ok=reciprocal
                    ? adaptive_detail::coupled_fold_newton<__float128,true>(rr,tt,pf,
                        24,1e-28,1e-24,&iterations,&residual,&step)
                    : adaptive_detail::coupled_fold_newton<__float128,false>(rr,tt,pf,
                        24,1e-28,1e-24,&iterations,&residual,&step);
                if(!(rr>0 && rr<image_radius_bound) || !adaptive_detail::event_finite(tt) ||
                   (!ok && !(residual<=1e-24)))return false;
                adaptive_detail::EventLocation location;
                adaptive_detail::store_refined_radius(location,rr,step,2,ok);
                candidate.radius=location.radius;candidate.radius_lo=location.radius_lo;
                candidate.radius_uncertainty=location.uncertainty;candidate.precision_tier=2;
                candidate.kind="physical_real";candidate.physically_real=true;
                if(reciprocal){candidate.fold_u_seed=(double)tt;candidate.fold_u_seed_valid=true;}
                else{candidate.fold_t_seed=(double)tt;candidate.fold_t_seed_valid=true;}
            }
            if(candidate.radius<lo || candidate.radius>hi)return false;
            // Clearing lens denominators introduces stationary solutions at
            // lens poles. Check the original lens equation before accepting
            // a polynomial fold. This is a proposal-residual test; endpoint
            // precision is still selected by the existing adaptive kernel.
            const long double m=reciprocal?candidate.fold_u_seed:candidate.fold_t_seed;
            const long double den=1+m*m;
            const std::complex<long double> direction(
                reciprocal?(m*m-1)/den:(1-m*m)/den,
                reciprocal?-2*m/den:2*m/den);
            const auto image=((long double)candidate.radius+candidate.radius_lo)*direction;
            const auto mapped=image-(long double)pf.m0/std::conj(image)-
                (1.L-pf.m0)/(std::conj(image)-(long double)pf.a);
            const long double distance=std::abs(mapped-std::complex<long double>(pf.X,pf.Y));
            const long double scale=std::max({1.L,(long double)candidate.radius,
                (long double)pf.rho,(long double)std::hypot(pf.X,pf.Y)});
            if(!std::isfinite(distance) || std::fabs(distance-pf.rho)>
                std::sqrt(std::numeric_limits<double>::epsilon())*scale)return false;
            if(std::fabs(candidate.radius-R)<nearest) {
                nearest=std::fabs(candidate.radius-R);event=candidate;found=true;
            }
            return true;
        };

        if(image_start_only) {
            const ImageStart* nearest_start=nullptr;
            double distance=std::numeric_limits<double>::infinity();
            for(const auto& start:image_starts)if(std::fabs(start.radius-R)<distance) {
                distance=std::fabs(start.radius-R);nearest_start=&start;
            }
            if(!nearest_start)return false;
            const auto& z=nearest_start->image;
            const double r=nearest_start->radius;
            const bool reciprocal=z.re<0;
            const double coordinate=reciprocal?-z.im/(r-z.re):z.im/(r+z.re);
            return attempt(coordinate,reciprocal);
        }
        const auto seed=adaptive_detail::double_event_estimate(R,pf,cfg.tol.mu_rtol,
#ifdef BOUNDARY_FRONTIER_LEGACY_EVENT_SEED
            false
#else
            true
#endif
        );
        if(seed.t_seed_valid) {
            const bool reciprocal=std::fabs(seed.t_seed)>1;
            if(attempt(reciprocal?-1/seed.t_seed:seed.t_seed,reciprocal))return true;
            if(attempt(reciprocal?seed.t_seed:-1/seed.t_seed,!reciprocal))return true;
        }
        for(bool reciprocal:{false,true}) {
            const auto pc=stable_coeff(R,reciprocal);
            double derivative[4]={4*pc[4],3*pc[3],2*pc[2],pc[1]};
            int degree=3;
            while(degree>0 && derivative[0]==0.) {
                for(int j=0;j<degree;++j)derivative[j]=derivative[j+1];--degree;
            }
            if(!degree)continue;
            for(auto z:aberth<double>(derivative,degree,32)) {
                if(std::fabs(z.im)>1e-7*(1+std::fabs(z.re)))continue;
                attempt(z.re,reciprocal);
            }
        }
        if(!found) {
            // Use the actual angular interval as the local continuation
            // anchor when a stationary-polynomial seed does not converge.
            // This extra solve is confined to the unresolved endpoint.
            const auto cert=certify_quartic(stable_coeff(R));
            if(cert.certified && cert.root_count>0) {
                const auto angles=adaptive_detail::adaptive_sturm_thetas(cert);
                const auto arcs=arc_set_from_root_thetas(R,pf,angles);
                for(auto arc:arcs.arcs) {
                    const double t0=std::tan(arc[0]/2),t1=std::tan(arc[1]/2);
                    const double u0=-1/t0,u1=-1/t1;
                    const bool reciprocal=std::max(std::fabs(u0),std::fabs(u1))<
                        std::max(std::fabs(t0),std::fabs(t1));
                    attempt(reciprocal?.5*(u0+u1):.5*(t0+t1),reciprocal);
                }
            }
        }
        if(!found)for(auto proposal:proposals)
            if(attempt(proposal.first,proposal.second,true))break;
        return found;
    };
    // Reuse count changes already encountered by the march. No independent
    // dense radial scan: refine only intervals with observed topology change.
    auto repair_observed=[&](bool include_empty=false) {
#ifdef BOUNDARY_FRONTIER_COST_PROFILE
    V2ProfileTimer repair_timer(&V2Profile::frontier_repair_ms);
#endif
    const std::size_t before=topo.events.size();
#ifdef BOUNDARY_FRONTIER_REPEAT_WITNESSES
    std::sort(probes.begin(),probes.end());
    probes.erase(std::unique(probes.begin(),probes.end()),probes.end());
#else
    seeded_frontier_detail::sort_unique_probes(probes,sorted_probe_prefix);
#endif
    const auto& observed=probes;
    for(std::size_t i=1;i<observed.size();++i) {
        const int left_count=std::max(0,observed[i-1].second);
        const int right_count=std::max(0,observed[i].second);
        if(left_count==right_count)continue;
        // Exterior zero-count transitions are handled by the support-edge
        // solve. During quadrature, every newly observed count change can
        // refine its own interval, including full-circle transitions.
        if(!include_empty && (!left_count || !right_count))continue;
        double lo=observed[i-1].first,hi=observed[i].first;
        bool already_partitioned=false;
        for(const auto& old:topo.events)if(old.radius>=lo && old.radius<=hi)already_partitioned=true;
        if(already_partitioned)continue;
        const int left=left_count;
        for(int j=0;j<8;++j) {
            const double mid=.5*(lo+hi);
            bool direct=false;
            const int count=precise_events?seeded_frontier_detail::physical_crossing_count(mid,pf):
                boundary_quartic_count(stable_coeff(mid),&direct);
            if(direct)++out.frontier.invariant_count_probes;
            else ++out.frontier.sturm_count_probes;
            ++out.frontier.radius_probes;
            if(count<0)break;
            if(count==left)lo=mid;else hi=mid;
        }
        RadialEvent event;
        bool seeded=false;
#ifndef BOUNDARY_FRONTIER_LEGACY_IMAGE_START
        ++out.frontier.image_start_attempts;
        seeded=!radial_bands && local_event(.5*(lo+hi),lo,hi,event,true);
        if(seeded)++out.frontier.image_start_accepted;
#endif
        if(seeded || local_event(.5*(lo+hi),lo,hi,event)) {
            bool known=false;
            for(const auto& old:topo.events)if(std::fabs(event.radius-old.radius)<=
                8*std::numeric_limits<double>::epsilon()*(1+event.radius))known=true;
            if(!known)topo.events.push_back(event);
        }
    }
    return topo.events.size()-before;
    };
    repair_observed();
    bool endpoints_resolved=true;
    if(inherited_edge_pairs)for(const auto& pair:*inherited_edge_pairs)
        for(double radius:{pair.left,pair.right}) {
            bool known=false;
            for(const auto& event:topo.events)
                if(event.physically_real && std::fabs(event.radius-radius)<
                   std::min(pair.scale*.25,1e-10*(1+radius)))known=true;
            if(known)continue;
            RadialEvent event;
            if(local_event(radius,radius-pair.scale*.5,radius+pair.scale*.5,event))
                topo.events.push_back(event);
            else endpoints_resolved=false;
        }
    for(auto b:merged) {
        bool band_resolved=true;
        const double inside_lo=b.r_lo,inside_hi=b.r_hi;
        // A coarse bracket locates the two exterior folds. Correct only
        // those endpoints, retaining split radii for the existing fold map.
        auto endpoint=[&](double R,double exterior,double refined_exterior) {
            const double certified_exterior=exterior;
            if(radial_bands) {
                for(int j=0;j<8;++j) {
                    const double mid=.5*(R+exterior);
                    const int count=has_image(mid);
                    if(count<0)break;
                    if(count)R=mid;else exterior=mid;
                }
                refined_exterior=exterior;
            }
#ifdef BOUNDARY_FRONTIER_COST_PROFILE
        V2ProfileTimer endpoint_timer(&V2Profile::frontier_endpoint_ms);
#endif
            RadialEvent e;
            // The bracket initializes Newton; acceptance uses the physical
            // stationary equations, not an empirical distance-to-bracket cut.
            // The original proposal selects a nearby stationary fold; the
            // image-seed shortcut additionally requires the refined bracket.
            bool seeded=false;
#ifndef BOUNDARY_FRONTIER_LEGACY_IMAGE_START
            // Reuse the final bisection bracket for this shortcut. A wider
            // bracket remains available to the original fallback, since
            // coefficient rounding may shift a nearly singular boundary.
            // A seed proposal is accepted only within that bracket; otherwise
            // retain the original quartic proposal and local fallback.
            ++out.frontier.image_start_attempts;
            seeded=!radial_bands && local_event(R,std::min(R,refined_exterior),std::max(R,refined_exterior),e,true);
            if(seeded)++out.frontier.image_start_accepted;
#endif
            if(!seeded && !local_event(R,std::min(R,exterior),
                                         std::max(R,exterior),e)) {
                // Incremental fallback: keep the bracket and add precision
                // only here, rather than rebuilding topology with D14.  A
                // fold elsewhere in the image disk is not a valid substitute
                // for the edge witnessed by this count-changing bracket.
                for(int j=0;j<16;++j) {
                    double mid=.5*(R+exterior);int state=has_image(mid);
                    if(state<0)break;
                    if(state)R=mid;else exterior=mid;
                }
                if(!local_event(R,std::min(R,exterior),
                                  std::max(R,exterior),e)) {
                    endpoints_resolved=false;band_resolved=false;return certified_exterior;
                }
            }
            for(const auto& old:topo.events)if(std::fabs(e.radius-old.radius)<=
                8*std::numeric_limits<double>::epsilon()*(1+e.radius))return old.radius;
            e.detail="seed frontier exterior fold";topo.events.push_back(e);
            return e.radius;
        };
        b.r_lo=endpoint(b.r_lo,b.outer_lo,b.near_outer_lo);
        b.r_hi=endpoint(b.r_hi,b.outer_hi,b.near_outer_hi);
        bool retains_seed=false;
        for(double r:radii)if(r>=b.r_lo && r<=b.r_hi){retains_seed=true;break;}
        if(!(b.r_hi>b.r_lo) || !retains_seed) {
            endpoints_resolved=false;band_resolved=false;
            b.r_lo=b.outer_lo;b.r_hi=b.outer_hi;
        }
        if(b.r_lo>topo.r_max)
            topo.cells.push_back({static_cast<int>(topo.cells.size()),topo.r_max,b.r_lo,
                .5*(topo.r_max+b.r_lo),ArcKind::kEmpty,0,Status::OK});
        std::vector<double> cuts{b.r_lo,b.r_hi};
        if(!band_resolved)for(double witness:{inside_lo,inside_hi})
            if(witness>b.r_lo&&witness<b.r_hi)cuts.push_back(witness);
        for(const auto& e:topo.events)if(e.radius>b.r_lo && e.radius<b.r_hi)cuts.push_back(e.radius);
        if(midpoint_split)cuts.push_back(.5*(b.r_lo+b.r_hi));
        std::sort(cuts.begin(),cuts.end());
        cuts.erase(std::unique(cuts.begin(),cuts.end()),cuts.end());
        for(std::size_t i=1;i<cuts.size();++i)if(cuts[i]>cuts[i-1])
            topo.cells.push_back({static_cast<int>(topo.cells.size()),cuts[i-1],cuts[i],
                .5*(cuts[i-1]+cuts[i]),ArcKind::kArcs,-1,Status::OK});
        topo.r_max=std::max(topo.r_max,b.r_hi);
    }
    topo.status=topo.cells.empty()?Status::TOPOLOGY_UNCERTAIN:Status::OK;
    out.frontier.bands=static_cast<int>(merged.size());
    out.frontier.discovery_completed=endpoints_resolved&&topo.status==Status::OK;
    out.frontier.reason=endpoints_resolved?"local_discovery_completed":"endpoint_unresolved";
    out.frontier.planning_ms=adaptive_detail::ms(start);
    // Deliberately no global event repair or legacy restart. Only the existing
    // adaptive nodes are refined, with accepted samples reused by that kernel.
    AdaptiveConfig exploration_cfg=cfg;
    // In the COM frame value nodes never carry joint tangents. Settle the
    // physical boundaries before choosing the tangent quadrature coordinates.
    const bool defer_replay=allow_deferred_replay && u==0 && cfg.with_jacobian &&
        cfg.fused_value_mesh && cfg.tangent_replay && !cfg.collect_diagnostics &&
        fused_gradient::com_tangent_frame(p.a,p.rho);
    if(defer_replay)exploration_cfg.tangent_replay=false;
    const auto recover_replay=[&]() {
        return epoch_seeded_radial_frontier(p,u,seeds,cfg,workspace,midpoint_split,
            support_plan,precise_events,inherited_edge_pairs,false);
    };
#ifndef BOUNDARY_FRONTIER_DISABLE_SHARED_NODE_COUNT
    exploration_cfg.reuse_frontier_count_kernel=true;
#endif
#ifndef BOUNDARY_FRONTIER_DISABLE_FOLD_STATE_HANDOFF
    exploration_cfg.prepared_fold_pair_seed=true;
#endif
#ifndef BOUNDARY_FRONTIER_DISABLE_WEIGHTED_RADIAL
    {
        exploration_cfg.weighted_radial=true;
        exploration_cfg.split_ld_radial=u>0;
    }
#endif
#ifndef BOUNDARY_FRONTIER_DISABLE_ANGULAR_VALUE_BUDGET
    if(u>0 && ((cfg.effective_gradient_policy()==GradientPolicy::None && !cfg.with_jacobian) || cfg.fused_value_mesh))
        exploration_cfg.angular_value_budget_fraction=0.05;
#endif
#ifndef BOUNDARY_FRONTIER_DISABLE_WARM_SEED_TOLERANCE
    exploration_cfg.warm_root_seed_tolerance=1e-10;
#endif
    exploration_cfg.yield_on_local_topology_change=true;
#ifndef BOUNDARY_FRONTIER_DISABLE_ENDPOINT_BUDGET
    if((cfg.effective_gradient_policy()==GradientPolicy::None && !cfg.with_jacobian) || cfg.fused_value_mesh)
        exploration_cfg.uniform_endpoint_budget_fraction=0.01;
#endif
    // Geometry, tolerance and existing event records are immutable within
    // this epoch. Repairs only append events; keep earlier error estimates.
    std::vector<std::pair<double,adaptive_detail::EventLocation>> epoch_event_errors;
    // The fast weighted controller is selected only when every initial
    // occupied span has the required endpoint structure. Do not impose its
    // conservative ledger on unrelated complex spans for a speculative gain.
    if(exploration_cfg.weighted_radial) {
        for(std::size_t i=0;i<topo.cells.size();++i) {
            const auto& cell=topo.cells[i];
            if(cell.kind==ArcKind::kEmpty)continue;
            bool left=false,right=false,seen=false,isolated=true;
            for(const auto& event:topo.events)if(adaptive_detail::adaptive_physical_fold_event(event)) {
                left=left||event.radius==cell.r_lo;right=right||event.radius==cell.r_hi;
            }
            for(const auto& probe:probes)if(probe.first>cell.r_lo && probe.first<cell.r_hi) {
                seen=true;if(probe.second!=2){isolated=false;break;}
            }
            const bool outside_left=i==0||topo.cells[i-1].kind==ArcKind::kEmpty;
            const bool outside_right=i+1==topo.cells.size()||topo.cells[i+1].kind==ArcKind::kEmpty;
            if(cell.kind!=ArcKind::kArcs || !left || !right || !seen || !isolated ||
               !outside_left || !outside_right) {
                exploration_cfg.weighted_radial=false;break;
            }
        }
    }
    std::vector<std::pair<double,double>> weighted_spans;
    fused_gradient::RegularPanelIntegrals regular_integrals;
    auto run_integral=[&](bool retain,bool can_retry) {
        regular_integrals.clear();
        weighted_spans.clear();
        if(exploration_cfg.weighted_radial) {
            for(const auto& cell:topo.cells)if(cell.kind==ArcKind::kArcs) {
                bool seen=false,isolated=true;
                for(const auto& probe:probes)if(probe.first>cell.r_lo && probe.first<cell.r_hi) {
                    seen=true;if(probe.second!=2){isolated=false;break;}
                }
                if(seen && isolated)weighted_spans.emplace_back(cell.r_lo,cell.r_hi);
            }
            exploration_cfg.weighted_radial_spans=&weighted_spans;
        }

        auto result=flux_adaptive_integrate(p,u,topo,exploration_cfg,workspace,retain,
            cfg.collect_diagnostics?nullptr:&epoch_event_errors,can_retry && cfg.fused_value_mesh && cfg.tangent_replay,
            cfg.fused_value_mesh?&regular_integrals:nullptr);
#ifdef BOUNDARY_FRONTIER_COST_PROFILE
        out.frontier.allocation_ms+=result.stats.allocation_ms;
        out.frontier.allocation_count+=result.stats.allocation_count;
        out.frontier.physical_ms+=result.stats.physical_ms;
        out.frontier.estimator_ms+=result.stats.estimator_ms;
        out.frontier.scheduler_ms+=result.stats.scheduler_ms;
        out.frontier.setup_ms+=result.stats.setup_ms;
        out.frontier.setup_event_ms+=result.stats.setup_event_ms;
        out.frontier.setup_panel_ms+=result.stats.setup_panel_ms;
        ++out.frontier.integration_calls;
#endif
        return result;
    };
    auto integration_start=adaptive_detail::Clock::now();
    out.integral=run_integral(false,cfg.max_panels>0);
    out.frontier.integration_ms+=adaptive_detail::ms(integration_start);
    // Integration nodes are exploration probes too. A newly observed count
    // change only splits its affected span; all unchanged panel samples and
    // boundary continuation state survive the additional adaptive call.
    for(std::size_t pass=0;pass<cfg.max_panels;++pass) {
        const auto repair_start=adaptive_detail::Clock::now();
#ifdef BOUNDARY_FRONTIER_REPEAT_WITNESSES
        for(const auto& sample:workspace.samples)
            if(sample.reliable && sample.local_crossings!=-1)
                probes.emplace_back(sample.R,sample.local_crossings);
#else
        sample_witnesses.append(workspace.samples,probes);
#endif
        const auto added=repair_observed(true);
        if(!added) {
            out.frontier.planning_ms+=adaptive_detail::ms(repair_start);
            if(out.integral.stats.local_topology_yields>0) {
                // A count witness can be too close to a rounded fold for
                // local Newton to identify a new event. Preserve the partial
                // panel and obtain additional quadrature witnesses in place.
                exploration_cfg.yield_on_local_topology_change=false;
                integration_start=adaptive_detail::Clock::now();
                out.integral=run_integral(true,pass+1<cfg.max_panels);
                out.frontier.integration_ms+=adaptive_detail::ms(integration_start);
                out.frontier.retained_nodes+=out.integral.stats.reused_nodes;
                continue;
            }
            break;
        }
        exploration_cfg.yield_on_local_topology_change=true;
        std::vector<CellPlan> split;
        for(auto cell:topo.cells) {
            std::vector<double> cuts{cell.r_lo,cell.r_hi};
            for(const auto& e:topo.events)if(e.radius>cell.r_lo && e.radius<cell.r_hi)cuts.push_back(e.radius);
            std::sort(cuts.begin(),cuts.end());cuts.erase(std::unique(cuts.begin(),cuts.end()),cuts.end());
            for(std::size_t i=1;i<cuts.size();++i) {
                auto part=cell;part.r_lo=cuts[i-1];part.r_hi=cuts[i];
                part.r_mid=.5*(part.r_lo+part.r_hi);part.index=static_cast<int>(split.size());
                split.push_back(part);
            }
        }
        topo.cells=std::move(split);++out.frontier.local_repairs;
        out.frontier.planning_ms+=adaptive_detail::ms(repair_start);
        integration_start=adaptive_detail::Clock::now();
        auto repaired=run_integral(true,pass+1<cfg.max_panels);
        out.frontier.integration_ms+=adaptive_detail::ms(integration_start);
        out.frontier.retained_nodes+=repaired.stats.reused_nodes;
        out.integral=std::move(repaired);
    }
    bool geometry_complete=false;
    auto pairs=geometry_experiment::detect(pf,topo,seeds,&geometry_complete,(1<<cfg.initial_level)-1);
    if(defer_replay) {
        exploration_cfg.tangent_replay=true;
        if(!geometry_complete || !out.integral.value_converged)return recover_replay();
    }
    pairs.erase(std::remove_if(pairs.begin(),pairs.end(),[&](const auto&pair){
        if(pair.scale>=(pair.band_hi-pair.band_lo)/((1<<cfg.initial_level)-1))return true;
        if(!pair.real||pair.existing)return false;
        auto known=[&](double r){for(auto e:topo.events)if(std::fabs(e.radius-r)<std::min(pair.scale*.25,1e-10*(1+r)))return true;return false;};
        return known(pair.left)&&known(pair.right);
    }),pairs.end());
    out.frontier.isolated_real_edge_pair=std::any_of(pairs.begin(),pairs.end(),[](const auto& pair){return pair.real&&pair.upper_edge;});
    for(const auto& pair:pairs)if(pair.real && pair.upper_edge)
        out.edge_pairs.push_back(pair);
    bool has_edge_repairs=false;
    pairs.erase(std::remove_if(pairs.begin(),pairs.end(),[&](const auto& pair){
        if(!pair.upper_edge)return false;
        if(fused_gradient::com_tangent_frame(p.a,p.rho) && (cfg.fold_maps||pair.existing))return true;
        has_edge_repairs=true;return false;
    }),pairs.end());
    if(pairs.empty()&&geometry_complete){
        if(defer_replay) {
            const auto nodes=out.integral.stats.node_evaluations;
            try {out.integral=run_integral(true,false);}
            catch(const fused_gradient::IncompleteTangentCandidate&){return recover_replay();}
            out.integral.stats.node_evaluations+=nodes;
        }
        out.frontier.evaluated_nodes=workspace.samples.size();out.integral.stats.topology_ms=out.frontier.planning_ms;return out;
    }
    // A complex pair changes only tangent replay coordinates, not physical
    // boundaries. Keep the accepted mesh, values and continuation state.
    // Newly discovered real folds still require the existing topology repair.
    const bool retain_geometry=std::all_of(pairs.begin(),pairs.end(),
        [](const auto&pair){return !pair.real || pair.existing || pair.upper_edge;});
    const auto original_events=topo.events.size();
    bool geometry_ok=true;
    for(const auto&pair:pairs)if(pair.real){
        for(double r:{pair.left,pair.right}){
            bool known=false;for(auto e:topo.events)if(std::fabs(e.radius-r)<std::min(pair.scale*.25,1e-10*(1+r)))known=true;
            if(known)continue;
            RadialEvent event;
            if(local_event(r,r-pair.scale*.5,r+pair.scale*.5,event))topo.events.push_back(event);
            else geometry_ok=false;
        }
    }
    if(!geometry_ok && defer_replay)return recover_replay();
    if(!geometry_ok){for(int j=0;j<5;++j){out.integral.grad_quality[j]=GradientQuality::Invalid;out.integral.grad_reason[j]=GradientReason::TopologyUnresolved;}return out;}
    std::vector<CellPlan> repaired_cells;
    for(const auto&cell:topo.cells){
        if(cell.kind==ArcKind::kEmpty){repaired_cells.push_back(cell);continue;}
        std::vector<double>cuts{cell.r_lo,cell.r_hi};
        for(const auto&e:topo.events)if(e.radius>cell.r_lo&&e.radius<cell.r_hi)cuts.push_back(e.radius);
        std::sort(cuts.begin(),cuts.end());cuts.erase(std::unique(cuts.begin(),cuts.end()),cuts.end());
        for(size_t k=1;k<cuts.size();++k){auto c=cell;c.r_lo=cuts[k-1];c.r_hi=cuts[k];c.r_mid=.5*(c.r_lo+c.r_hi);c.n_crossings=-1;repaired_cells.push_back(c);}
    }
    for(size_t k=0;k<repaired_cells.size();++k)repaired_cells[k].index=int(k);
    const bool unchanged_geometry=retain_geometry && topo.events.size()==original_events &&
        repaired_cells.size()==topo.cells.size() &&
        std::equal(repaired_cells.begin(),repaired_cells.end(),topo.cells.begin(),
            [](const CellPlan& a,const CellPlan& b) {
                return a.index==b.index && a.r_lo==b.r_lo && a.r_hi==b.r_hi && a.r_mid==b.r_mid &&
                       a.kind==b.kind && a.n_crossings==b.n_crossings && a.status==b.status;
            });
    topo.cells=std::move(repaired_cells);
    if(fused_gradient::com_tangent_frame(p.a,p.rho))
        pairs.erase(std::remove_if(pairs.begin(),pairs.end(),[](const auto& pair){return pair.upper_edge;}),pairs.end());
    if(defer_replay && (pairs.empty() || !retain_geometry ||
       out.integral.stats.node_evaluations>=cfg.max_node_evals))return recover_replay();
    std::optional<geometry_experiment::Scope> geometry_scope;
    geometry_scope.emplace(pairs);
    if(!pairs.empty() || has_edge_repairs){
        const auto first_nodes=out.integral.stats.node_evaluations;
        AdaptiveConfig extra_cfg=exploration_cfg;
        extra_cfg.max_node_evals=first_nodes<cfg.max_node_evals?cfg.max_node_evals-first_nodes:0;
        if(extra_cfg.max_node_evals>0) {
            try {
                out.integral=flux_adaptive_integrate(p,u,topo,extra_cfg,workspace,retain_geometry,
                    cfg.collect_diagnostics?nullptr:&epoch_event_errors,false,nullptr,
                    unchanged_geometry?&regular_integrals:nullptr);
            } catch(const fused_gradient::IncompleteTangentCandidate& failure) {
                if(defer_replay){geometry_scope.reset();return recover_replay();}
                if(!(out.integral.mu>0) || !std::isfinite(out.integral.mu) ||
                   !std::all_of(out.integral.grad_mu.begin(),out.integral.grad_mu.end(),
                       [](double component){return std::isfinite(component);}))throw;
                out.edge_pair_replay_failed=true;
                out.integral.stats.node_evaluations=failure.node_evaluations;
                out.integral.grad_quality.fill(GradientQuality::Invalid);
                out.integral.grad_reason.fill(GradientReason::TopologyUnresolved);
            }
        }
        else for(int j=0;j<5;++j){out.integral.grad_quality[j]=GradientQuality::Invalid;out.integral.grad_reason[j]=GradientReason::BudgetExceeded;}
        out.integral.stats.node_evaluations+=first_nodes;
    }
    if(!geometry_complete)for(int j=0;j<5;++j){out.integral.grad_quality[j]=GradientQuality::Invalid;out.integral.grad_reason[j]=GradientReason::TopologyUnresolved;}
    out.edge_pair_replay_completed=!fused_gradient::com_tangent_frame(p.a,p.rho) && has_edge_repairs && geometry_complete &&
        std::all_of(out.integral.grad_quality.begin(),out.integral.grad_quality.end(),
            [](GradientQuality quality){return quality!=GradientQuality::Invalid && quality!=GradientQuality::NotRequested;}) &&
        std::all_of(out.integral.grad_mu.begin(),out.integral.grad_mu.end(),
            [](double component){return std::isfinite(component);});
    out.frontier.evaluated_nodes=workspace.samples.size();
    out.integral.stats.topology_ms=out.frontier.planning_ms;
    return out;
}
} // namespace lcbinint::algebraic_boundary::tangent
