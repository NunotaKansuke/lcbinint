#pragma once
#include "radial_panel.hpp"
#include "gradient_angular_chart.hpp"
#include "gradient_radial_chart.hpp"
#include "gradient_hermite.hpp"
#include "root_pair_angular.hpp"

namespace lcbinint::algebraic_boundary::triple {
// The primal frontier owns discovery, root-count proofs and its requested
// flux accuracy. A tangent call retains only its accepted panels for replay.
// Ordinary value calls never allocate this tape or execute tangent kernels.
struct ValueIntegralTrace {
    struct Panel {
        std::unique_ptr<RadialPanel<false>> primal;
        AngularOptions options;
        std::optional<ImageExclusion> inclusion;
        std::vector<ImageExclusion> exclusions;
        explicit Panel(std::unique_ptr<RadialPanel<false>> value):primal(std::move(value)),options(primal->angular_options()) {
            if(options.inclusion)inclusion=*options.inclusion;
            if(options.exclusions)exclusions=*options.exclusions;
            options.inclusion=nullptr;options.exclusions=nullptr;
        }
        AngularOptions angular_options() const {
            auto out=options;out.inclusion=inclusion?&*inclusion:nullptr;
            out.exclusions=exclusions.empty()?nullptr:&exclusions;return out;
        }
    };
    double relative_tolerance=1e-5;
    std::vector<Panel> panels;
};
struct ShapeGradientResult {
    std::array<double,8> uniform{},limb{};
    double uniform_flux=0,limb_flux=0;
    std::size_t evaluations=0,quad_samples=0,continued_radii=0,global_radii=0;
    std::size_t reused_gradient_panels=0,reused_gradient_radii=0,geometry_checked_panels=0;
    std::size_t paired_arcs=0,paired_declines=0,paired_uniform_arcs=0,critical_pairs=0,wide_coefficient_packets=0,quad_coefficient_packets=0;
    bool completed=false;
    const char* reason="gradient_replay_incomplete";
};
namespace shape_gradient_detail {
struct Ray {
    const Geometry& p;
    double R,primary,radial,rho2,source_size;
    Ray(const Geometry& geometry,double radius):p(geometry),R(radius),
        primary((1-p.m1-p.m2)/R),radial(R-primary),rho2(p.rho*p.rho),source_size(std::hypot(p.X,p.Y)){}
    // A concave phi has no positive interior minimum, hence no complex-pair
    // angular chart is needed. Bound g' and g'' on the whole arc using each
    // pole's minimum distance, rather than inferring this from a few samples.
    bool strictly_concave(double lo,double hi) const {
        const double half=(hi-lo)*.5,mid=lo+half,pad=1e-12;
        if(!(half>0 && half<1))return false;
        const Complex w(std::cos(mid),std::sin(mid)),z=R*w;
        Complex g=radial*w-Complex(p.X,p.Y),shear{};
        double first=std::abs(radial),second=first;
        const std::array<Complex,2> lenses{Complex(p.a,0),Complex(p.bx,p.by)};
        const std::array<double,2> masses{p.m1,p.m2};
        for(int k=0;k<2;++k) {
            if(masses[k]==0)continue;
            const Complex delta=z-lenses[k];
            const double distance=std::abs(delta)-R*half-pad*(1+R+std::abs(lenses[k]));
            if(!(distance>0))return false;
            const Complex inverse=inverse_conjugate(delta);
            g-=masses[k]*inverse;shear+=masses[k]*inverse*inverse;
            const double bound=masses[k]*R/(distance*distance);
            first+=bound;second+=bound*(1+2*R/distance);
        }
        const Complex gt=Complex(0,1)*(radial*w-std::conj(z)*shear);
        first*=1+pad;second*=1+pad;
        const double lower=(1-pad)*std::abs(gt)-half*second-pad;
        const double upper=(1+pad)*std::abs(g)+half*first+pad;
        return lower>0 && lower*lower>(1+pad)*upper*second;
    }
    template<bool Parameters=true> Evaluation<true> sample(double theta,double& phi_error,double* curvature=nullptr)const {
        const Complex w(std::cos(theta),std::sin(theta)),z=R*w;
        const Complex i0=w/R,i1=inverse_conjugate(z-Complex(p.a,0)),
            i2=inverse_conjugate(z-Complex(p.bx,p.by));
        const Complex g=radial*w-Complex(p.X,p.Y)-p.m1*i1-p.m2*i2;
        const double norm=std::norm(g),eps=std::numeric_limits<double>::epsilon();
        const double deflection=primary+p.m1*radius_value_detail::bound_magnitude(i1,std::norm(i1))+p.m2*radius_value_detail::bound_magnitude(i2,std::norm(i2));
        const double shear_bound=(1-p.m1-p.m2)/(R*R)+p.m1*std::norm(i1)+p.m2*std::norm(i2);
        const double delta=32*eps*(R+source_size+deflection+R*shear_bound);
        phi_error=(2*radius_value_detail::bound_magnitude(g,norm)*delta+delta*delta)/rho2+16*eps*(1+norm/rho2);
        const auto derivative=[&](Complex dg){return -2*(g.real()*dg.real()+g.imag()*dg.imag())/rho2;};
        Evaluation<true> out{};out.phi=1-norm/rho2;
        const Complex shear=(1-p.m1-p.m2)*i0*i0+p.m1*i1*i1+p.m2*i2*i2;
        out.dR=derivative(w+std::conj(w)*shear);
        out.dtheta=derivative(Complex(0,1)*(z-std::conj(z)*shear));
        if(curvature) {
            const Complex gt=Complex(0,1)*(z-std::conj(z)*shear);
            const Complex cubic=(1-p.m1-p.m2)*i0*i0*i0+p.m1*i1*i1*i1+p.m2*i2*i2*i2;
            const Complex gtt=-(z+std::conj(z)*shear)+2.*std::conj(z)*std::conj(z)*cubic;
            *curvature=-2*(std::norm(gt)+std::real(std::conj(g)*gtt))/rho2;
        }
        if constexpr(Parameters)out.dp={derivative(-1.),derivative(Complex(0,-1)),2*norm/(rho2*p.rho),
            derivative(i0-i1),derivative(i0-i2),derivative(-p.m1*i1*i1),
            derivative(-p.m2*i2*i2),derivative(Complex(0,1)*p.m2*i2*i2)};
        return out;
    }
};
struct Endpoint {double theta=0,radial_motion=0,slope=0;std::array<double,8> motion{};};
inline bool endpoint(double R,const Geometry& p,double theta,double width,
                     Endpoint& out,ShapeGradientResult& work,PolarMixedJet* mixed=nullptr) {
    const double initial=theta,eps=std::numeric_limits<double>::epsilon();
    bool resolved=false;Evaluation<true> jet{};Ray ray(p,R);double roundoff=0;
    if(mixed) {
        // Retained primal endpoints usually already satisfy the Newton stop.
        // Evaluate their tangent once instead of repeating a spatial polish.
        *mixed=polar_mixed(R,theta,p);++work.evaluations;
        const double step=mixed->phi/mixed->t;
        if(std::isfinite(step) && std::abs(step)<32*eps*(1+std::abs(theta)) &&
           mixed->roundoff<std::abs(mixed->t)*width*1e-7) {
            out.theta=theta;out.radial_motion=-mixed->r/mixed->t;out.slope=mixed->t;
            for(int j=0;j<8;++j)out.motion[j]=-mixed->p[j]/mixed->t;
            return std::all_of(out.motion.begin(),out.motion.end(),[](double x){return std::isfinite(x);});
        }
    }
    for(int k=0;k<10;++k) {
        jet=ray.sample<false>(theta,roundoff);
        const double step=jet.phi/jet.dtheta;
        if(!std::isfinite(step) || std::abs(theta-initial)+std::abs(step)>.25*width)return false;
        theta-=step;
        if(std::abs(step)<32*eps*(1+std::abs(theta))) {resolved=true;break;}
    }
    if(resolved) {
        if(mixed) {
            *mixed=polar_mixed(R,theta,p);roundoff=mixed->roundoff;
            jet.phi=mixed->phi;jet.dR=mixed->r;jet.dtheta=mixed->t;jet.dp=mixed->p;
        } else jet=ray.sample(theta,roundoff);
        ++work.evaluations;
        resolved=std::isfinite(jet.dtheta) && roundoff<std::abs(jet.dtheta)*width*1e-7;
    }
    if(resolved) {
        out.theta=theta;out.radial_motion=-jet.dR/jet.dtheta;out.slope=jet.dtheta;
        for(int j=0;j<8;++j)out.motion[j]=-jet.dp[j]/jet.dtheta;
    } else {
        // Hermite replay can retain its primal panel and use the incumbent
        // local repair without computing a promoted mixed jet speculatively.
        if(mixed)return false;
        // Upgrade only the unresolved endpoint; the primal proof and every
        // other radius stay retained. No broad small-arc quad threshold.
        using Q=local_precision::Q;Q refined;
        if(!local_precision::endpoint(R,initial,p,refined))return false;
        const auto q=local_precision::evaluate<true>(Q(R),refined,p);
        ++work.quad_samples;++work.evaluations;
        if(q.dtheta==0 || !finiteq(q.dtheta))return false;
        out.theta=double(refined);out.radial_motion=double(-q.dR/q.dtheta);out.slope=double(q.dtheta);
        for(int j=0;j<8;++j)out.motion[j]=double(-q.dp[j]/q.dtheta);
    }
    return std::all_of(out.motion.begin(),out.motion.end(),[](double x){return std::isfinite(x);});
}
struct RadiusAnchor {
    double radius=0;
    std::size_t count=0;
    struct Arc {double lo,hi,dlo,dhi;};
    std::array<Arc,3> arcs{};
};
struct RadiusResult {std::array<double,8> uniform{},limb{};double f0=0,fh=0;};
inline bool radius(double R,const Geometry& p,const AngularTopology& topology,
                   bool with_limb,int level,const std::array<double,8>& motion,RadiusResult& out,ShapeGradientResult& work,double seed_radius,RadiusAnchor* anchor=nullptr,std::unique_ptr<root_pair_detail::RadialCache<8>>* pair_table=nullptr,double value_gate=1e-6) {
    const bool full=topology.roots.empty();Ray ray(p,R);
    RadiusAnchor next_anchor;next_anchor.radius=R;
    const bool nearby=anchor && anchor->count==topology.arcs.size() &&
        std::abs(R-anchor->radius)<std::abs(R-seed_radius);
    std::array<AngularArc,3> resolved_arcs{};std::size_t resolved_count=0;
    std::optional<root_pair_detail::Coefficients<8>> coefficients;
    for(const auto& arc:topology.arcs) {
        Endpoint lo,hi;lo.theta=arc.lo;hi.theta=arc.hi;
        if(!full) {
            const double width=arc.hi-arc.lo;double l=arc.lo,h=arc.hi;
            bool predicted=false;
            if(nearby) {
                double best=width*.25;
                for(std::size_t i=0;i<anchor->count;++i) {
                    const auto& a=anchor->arcs[i];
                    const double shift=2*std::acos(-1.)*std::round((arc.lo-a.lo)/(2*std::acos(-1.)));
                    const double dl=a.lo+shift+a.dlo*(R-anchor->radius),dh=a.hi+shift+a.dhi*(R-anchor->radius);
                    const double distance=std::max(std::abs(dl-arc.lo),std::abs(dh-arc.hi));
                    if(distance<best){best=distance;l=dl;h=dh;predicted=true;}
                }
            }
            if(!predicted && seed_radius!=R) {
                Ray seed_ray(p,seed_radius);double unused=0;
                const auto jl=seed_ray.sample<false>(l,unused),jh=seed_ray.sample<false>(h,unused);
                const double dl=-(R-seed_radius)*jl.dR/jl.dtheta,dh=-(R-seed_radius)*jh.dR/jh.dtheta;
                if(std::abs(dl)<width*.25)l+=dl;if(std::abs(dh)<width*.25)h+=dh;
            }
            if(!endpoint(R,p,l,width,lo,work)){work.reason="gradient_replay_left_endpoint";return false;}
            if(!endpoint(R,p,h,width,hi,work)){work.reason="gradient_replay_right_endpoint";return false;}
            if(!(lo.slope>0 && hi.slope<0)){work.reason="gradient_replay_endpoint_orientation";return false;}
            if(!(hi.theta>lo.theta) || resolved_count==resolved_arcs.size())return false;
            // The retained band supplies the root count. Distinct, disjoint
            // continued arcs must still account for that count: reject a
            // Newton jump onto an already found positive interval.
            for(std::size_t i=0;i<resolved_count;++i)for(int turn:{-1,0,1}) {
                const double shift=turn*2*std::acos(-1.);
                if(std::max(lo.theta,resolved_arcs[i].lo+shift)<std::min(hi.theta,resolved_arcs[i].hi+shift))return false;
            }
            resolved_arcs[resolved_count++]={lo.theta,hi.theta};
            double unused=0;if(!(ray.sample<false>((lo.theta+hi.theta)*.5,unused).phi>0)){work.reason="gradient_replay_membership";return false;}
            for(int j=0;j<8;++j)out.uniform[j]+=R*(hi.motion[j]-lo.motion[j]+
                (hi.radial_motion-lo.radial_motion)*motion[j]);
        }
        if(next_anchor.count<next_anchor.arcs.size())next_anchor.arcs[next_anchor.count++]={lo.theta,hi.theta,lo.radial_motion,hi.radial_motion};
        const double f0=R*(hi.theta-lo.theta);out.f0+=f0;
        for(int j=0;j<8;++j)out.uniform[j]+=motion[j]*f0/R;
        if(!with_limb)continue;
        std::optional<AngularChart> retained;
        if(const auto pair=critical_arc<8>(ray,R,p,lo.theta,hi.theta,!full,motion,work,coefficients,pair_table,retained)) {
            ++work.paired_arcs;out.fh+=pair->flux;for(int j=0;j<8;++j)out.limb[j]+=pair->gradient[j];continue;
        }
        ++work.paired_declines;
        const double half=(hi.theta-lo.theta)*.5,mid=lo.theta+half;
        if(const auto chart=complex_arc_chart(ray,R,p,lo.theta,hi.theta,!full,motion,work,&retained)) {
            if(!chart->valid){work.reason="gradient_replay_angular_chart";return false;}
            out.fh+=chart->flux;
            for(int j=0;j<8;++j)out.limb[j]+=chart->gradient[j];
            continue;
        }
        struct AngularPoint {double flux=0;std::array<double,8> tangent{};bool ready=false;};
        const int maximum=std::max(level,8);std::vector<AngularPoint> cache(1<<maximum);
        double previous=0;bool accepted=false;
        local_precision::Arc<true> precise;
        for(int current_level=2;current_level<=maximum;++current_level) {
        const auto& rule=angular_rule_extended(current_level);const int m=1<<current_level;
        double total_flux=0;std::array<double,8> total_gradient{};
        for(int k=1;k<m;++k) {
            const double x=rule.x[k-1],shape=full?1:(1-x)*(1+x),theta=mid+half*x;
            auto& point=cache[k<<(maximum-current_level)];
            if(!point.ready) {
            double phi_error=0;const auto jet=ray.sample(theta,phi_error);++work.evaluations;
            auto& tangent=point.tangent;auto& flux=point.flux;
            if(!(jet.phi>0) || phi_error>tangent_phi_roundoff*jet.phi) {
                using Q=local_precision::Q;
                if(!precise.ready) {
                    if(full){precise.lo=Q(lo.theta);precise.hi=Q(hi.theta);}
                    else {
                        if(!local_precision::endpoint(R,lo.theta,p,precise.lo) ||
                           !local_precision::endpoint(R,hi.theta,p,precise.hi))return false;
                        const auto lq=local_precision::evaluate<true>(Q(R),precise.lo,p),
                                   hq=local_precision::evaluate<true>(Q(R),precise.hi,p);
                        for(int j=0;j<8;++j){precise.dlo[j]=-(lq.dp[j]+lq.dR*Q(motion[j]))/lq.dtheta;
                            precise.dhi[j]=-(hq.dp[j]+hq.dR*Q(motion[j]))/hq.dtheta;}
                    }
                    precise.ready=true;
                }
                const Q halfq=(precise.hi-precise.lo)/2,xq=Q(x);
                const auto q=local_precision::evaluate<true>(Q(R),precise.lo+halfq*(1+xq),p);++work.quad_samples;
                if(!(q.phi>0) || !finiteq(q.phi))return false;
                const Q root=sqrtq(q.phi/Q(shape));flux=double(Q(R)*halfq*root);
                for(int j=0;j<8;++j) {
                    const Q angle_motion=(precise.dlo[j]*(1-xq)+precise.dhi[j]*(1+xq))/2;
                    tangent[j]=double(Q(motion[j])*halfq*root+Q(R)*(halfq*(q.dp[j]+q.dR*Q(motion[j])+q.dtheta*angle_motion)/(2*root*Q(shape))+
                        root*(precise.dhi[j]-precise.dlo[j])/2));
                }
            } else {
                const double root=std::sqrt(jet.phi/shape);flux=R*half*root;
                for(int j=0;j<8;++j) {
                    const double dl=lo.motion[j]+lo.radial_motion*motion[j],dh=hi.motion[j]+hi.radial_motion*motion[j];
                    const double angle_motion=(dl*(1-x)+dh*(1+x))*.5;
                    tangent[j]=motion[j]*half*root+R*(half*(jet.dp[j]+jet.dR*motion[j]+jet.dtheta*angle_motion)/(2*root*shape)+root*(dh-dl)*.5);
                }
            }
            point.ready=true;
            }
            // Differentiate the regularized endpoint map. Value and tangent
            // use the same second-kind nodes; only the tangent replay carries
            // endpoint/radial motion and its conditional precision repair.
            const double weight=full?rule.w[k-1]:rule.norm_w[k-1];
            total_flux+=weight*point.flux;
            for(int j=0;j<8;++j)total_gradient[j]+=weight*point.tangent[j];
        }
        if(current_level>=3 && (std::abs(total_flux-previous)<=value_gate*std::abs(total_flux) || current_level==maximum)) {
            out.fh+=total_flux;for(int j=0;j<8;++j)out.limb[j]+=total_gradient[j];accepted=true;break;
        }
        previous=total_flux;
        }
        if(!accepted)return false;
    }
    if(anchor)*anchor=next_anchor;
    return true;
}
} // namespace shape_gradient_detail
} // namespace lcbinint::algebraic_boundary::triple
#include "gradient_hermite_replay.hpp"
namespace lcbinint::algebraic_boundary::triple {
inline ShapeGradientResult replay_shape_gradient(const Geometry& p,double limb,
                                                 const ValueIntegralTrace& trace,const RadialEventPlan& support,int minimum_radial=6,int minimum_angular=4) {
    ShapeGradientResult out;
    struct EventMotion {double radius;Complex position;std::array<double,8> dp;};
    std::vector<EventMotion> events;
    for(auto event:support.events) {
        EventMotion record;record.radius=event.radius;
        // The primal already proved existence and uniqueness in this box.
        // Reuse arithmetic-floor boxes directly; replay needs the event's
        // velocity, not a second existence proof. Only wider enclosures need
        // the incumbent local refinement before evaluating that velocity.
        const double floor=128*std::numeric_limits<double>::epsilon();
        if((event.radius_hi-event.radius_lo>floor*(1+std::abs(event.radius)) ||
            event.coordinate_hi-event.coordinate_lo>floor*(1+std::abs(event.coordinate))) &&
           !refine_event_center(event,p,true)){out.reason="gradient_replay_event";return out;}
        const double theta=(event.reciprocal?std::acos(-1.):0)+2*std::atan(event.coordinate);
        const auto jet=evaluate<true>(event.radius,theta,p);++out.evaluations;
        if(!std::isfinite(jet.dR) || jet.dR==0)return out;
        for(int j=0;j<8;++j)record.dp[j]=-jet.dp[j]/jet.dR;
        record.position=std::polar(event.radius,theta);events.push_back(record);
    }
    std::unique_ptr<root_pair_detail::RadialCache<8>> pair_table;
    for(const auto& ptr:trace.panels) {
        const auto& panel=*ptr.primal;const auto& map=panel.radial_map();
        const bool weighted=panel.weighted_radial();
        std::vector<const EventMotion*> domain;
        for(const auto& e:events) {
            if(ptr.inclusion && std::abs(e.position-ptr.inclusion->center)>ptr.inclusion->radius)continue;
            bool excluded=false;for(const auto& ball:ptr.exclusions)if(std::abs(e.position-ball.center)<ball.radius)excluded=true;
            if(!excluded)domain.push_back(&e);
        }
        std::sort(domain.begin(),domain.end(),[](const auto*a,const auto*b){return a->radius<b->radius;});
        const auto velocity=[&](double R) {
            std::array<double,8> v{};
            const EventMotion*lo=nullptr,*hi=nullptr;
            for(const auto*e:domain) {
                if(std::abs(e->radius-R)<=32*std::numeric_limits<double>::epsilon()*(1+R))return e->dp;
                if(e->radius<R)lo=e;else {hi=e;break;}
            }
            if(lo && hi)for(int j=0;j<8;++j)v[j]=lo->dp[j]+(hi->dp[j]-lo->dp[j])*(R-lo->radius)/(hi->radius-lo->radius);
            return v;
        };
        const auto left=velocity(map.a),right=velocity(map.b);
        if(limb==0 && panel.full_annulus()) {
            const double pi=std::acos(-1.);
            out.uniform_flux+=pi*(map.b-map.a)*(map.a+map.b);
            for(int j=0;j<8;++j)out.uniform[j]+=2*pi*(map.b*right[j]-map.a*left[j]);
            continue;
        }
        std::array<double,8>slope;for(int j=0;j<8;++j)slope[j]=(right[j]-left[j])/(map.b-map.a);
        const bool reusable=panel.level()>=3 && panel.level()<=5;
        if(reusable)++out.geometry_checked_panels;
        if(reusable && shape_gradient_detail::hermite_boundary_resolved(panel,p,limb>0)) {
            const auto& h=shape_gradient_detail::hermite_rule(panel.level(),weighted);
            ShapeGradientResult piece;bool valid=true;
            for(std::size_t k=0;k<h.x.size();++k) {
                const int slot=int(k+1)<<(8-panel.level());
                const auto& seed=panel.retained_radii()[slot];
                if(!seed){valid=false;break;}
                const double x=h.x[k],R=seed->radius(),shape=(1-x)*(1+x);
                const auto mapped=weighted?FoldRadialMap{map.a,map.b,false,false}(x):map(x);
                std::array<double,8> velocity;for(int j=0;j<8;++j)velocity[j]=left[j]+slope[j]*(R-map.a);
                shape_gradient_detail::HermiteRadius value;
                if(!shape_gradient_detail::hermite_radius(R,p,seed->topology,velocity,slope,value,piece,limb>0,std::max(seed->level(),minimum_angular),.05*trace.relative_tolerance)){valid=false;break;}
                const double jac=mapped[1];
                double jac_prime=0;
                if(!weighted) {
                    const double pi=std::acos(-1.);
                    if(map.left && map.right)jac_prime=pi*pi*(map.b-map.a)/8*std::cos(pi*(1+x)*.5);
                    else if(map.left)jac_prime=(map.b-map.a)*.5;
                    else if(map.right)jac_prime=-(map.b-map.a)*.5;
                }
                const double scale=weighted?1/std::sqrt(shape):1;
                const double a=h.value[k]*jac*scale+h.derivative[k]*scale*(jac_prime+(weighted?jac*x/shape:0));
                const double b=h.derivative[k]*jac*jac*scale;
                piece.uniform_flux+=a*value.flux+b*value.radial_flux;
                piece.limb_flux+=a*value.limb_flux+b*value.radial_limb_flux;
                for(int j=0;j<8;++j){piece.uniform[j]+=a*value.gradient[j]+b*value.radial_gradient[j];piece.limb[j]+=a*value.limb_gradient[j]+b*value.radial_limb_gradient[j];}
            }
            out.evaluations+=piece.evaluations;out.quad_samples+=piece.quad_samples;
            if(valid){++out.reused_gradient_panels;out.reused_gradient_radii+=h.x.size();out.uniform_flux+=piece.uniform_flux;out.limb_flux+=piece.limb_flux;for(int j=0;j<8;++j){out.uniform[j]+=piece.uniform[j];out.limb[j]+=piece.limb[j];}continue;}
        }
        const int level=std::max(panel.level(),minimum_radial);
        const auto& rule=shape_gradient_detail::gauss_rule(level==6?12:std::max(12,1<<(level-1)));
        // A second real fold just outside a band produces the same close-pair
        // boundary layer as in binary Gaussian replay. A sine map resolves
        // one fold, but not that pair: use its known geometric separation.
        double left_scale=INFINITY,right_scale=INFINITY;
        const double matching=64*std::numeric_limits<double>::epsilon()*(1+map.b);
        for(const auto* e:domain) {
            if(e->radius<map.a-matching)left_scale=std::min(left_scale,(map.a-e->radius)*.5);
            if(e->radius>map.b+matching)right_scale=std::min(right_scale,(e->radius-map.b)*.5);
        }
        bool left_event=false,right_event=false;
        for(const auto*e:domain){left_event|=std::abs(e->radius-map.a)<matching;right_event|=std::abs(e->radius-map.b)<matching;}
        const bool left_chart=left_event && left_scale<(map.b-map.a)*.125;
        const bool right_chart=right_event && right_scale<(map.b-map.a)*.125;
        std::vector<std::array<double,2>> nodes;
        const auto add_chart=[&](double a,double b,bool at_left,double scale,bool outer_fold) {
            // Removing the close-pair scale permits half the ordinary order
            // in each bounded chart cell, without a derivative-error loop.
            const auto& rule=shape_gradient_detail::gauss_rule(std::max(12,1<<(level-2)));
            const double length=b-a,limit=2*std::asinh(std::sqrt(length/(2*scale)));
            const int cells=std::max(1,int(std::ceil(limit)));
            for(int cell=0;cell<cells;++cell) {
                const FoldRadialMap tmap{limit*cell/cells,limit*(cell+1)/cells,false,outer_fold&&cell+1==cells};
                for(std::size_t k=0;k<rule.x.size();++k) {
                    const auto t=tmap(rule.x[k]);const double sh=std::sinh(t[0]*.5);
                    const double distance=2*scale*sh*sh;
                    nodes.push_back({at_left?a+distance:b-distance,rule.w[k]*scale*std::sinh(t[0])*t[1]});
                }
            }
        };
        if(left_chart && right_chart) {
            const double mid=map.a+(map.b-map.a)*.5;
            add_chart(map.a,mid,true,left_scale,false);add_chart(mid,map.b,false,right_scale,false);
        } else if(left_chart)add_chart(map.a,map.b,true,left_scale,map.right);
        else if(right_chart)add_chart(map.a,map.b,false,right_scale,map.left);
        else for(std::size_t k=0;k<rule.x.size();++k) {
            const auto mapped=weighted?FoldRadialMap{map.a,map.b,true,true}(rule.x[k]):map(rule.x[k]);
            nodes.push_back({mapped[0],rule.w[k]*mapped[1]});
        }
        std::vector<const RadiusWorkspace<false>*> seeds;
        for(const auto& radius:panel.retained_radii())if(radius)seeds.push_back(radius.get());
        if(seeds.empty()){out.reason="gradient_replay_empty_panel";return out;}
        std::sort(seeds.begin(),seeds.end(),[](const auto*a,const auto*b){return a->radius()<b->radius();});
        std::vector<shape_gradient_detail::RadialComplexPair> complex_pairs;
        for(std::size_t s=0;s<5;++s) {
            const auto* seed=seeds[(seeds.size()-1)*(s+2)/8];
            for(const auto& root:seed->topology.roots) {
                const auto pair=shape_gradient_detail::radial_complex_pair(seed->radius(),(root.lo+root.hi)*.5,map.a,map.b,p);
                if(!pair)continue;bool known=false;
                for(const auto& old:complex_pairs)if(std::abs(old.center-pair->center)<1e-6*(map.b-map.a))known=true;
                if(!known)complex_pairs.push_back(*pair);
            }
        }
        if(!complex_pairs.empty()) {
            const auto& rule=shape_gradient_detail::gauss_rule(std::max(12,1<<(level-2)));
            std::sort(complex_pairs.begin(),complex_pairs.end(),[](auto a,auto b){return a.center<b.center;});nodes.clear();
            for(std::size_t index=0;index<complex_pairs.size();++index) {
                const auto pair=complex_pairs[index];
                const double a=index?(complex_pairs[index-1].center+pair.center)*.5:map.a;
                const double b=index+1<complex_pairs.size()?(pair.center+complex_pairs[index+1].center)*.5:map.b;
                const double lower=std::asinh((a-pair.center)/pair.scale),upper=std::asinh((b-pair.center)/pair.scale);
                const int cells=std::max(1,int(std::ceil(upper-lower)));
                for(int cell=0;cell<cells;++cell) {
                    const FoldRadialMap tmap{lower+(upper-lower)*cell/cells,lower+(upper-lower)*(cell+1)/cells,
                        index==0&&cell==0&&map.left,index+1==complex_pairs.size()&&cell+1==cells&&map.right};
                    for(std::size_t k=0;k<rule.x.size();++k) {
                        const auto t=tmap(rule.x[k]);nodes.push_back({pair.center+pair.scale*std::sinh(t[0]),rule.w[k]*pair.scale*std::cosh(t[0])*t[1]});
                    }
                }
            }
        }
        // Carry a successful endpoint and its radial velocity into the next
        // quadrature sample. The primal anchors remain available for every
        // local repair; a failed attempt never advances this moving anchor.
        // A shape derivative admits any interior radial velocity matching
        // the physical boundary motions. Interpolate the neighboring real
        // folds too: this removes their derivative boundary layers without
        // adding nodes, roots or a derivative-relative error controller.
        const EventMotion *outer_left=nullptr,*outer_right=nullptr;
        for(const auto* e:domain) {
            if(e->radius<map.a-matching && (!outer_left || e->radius>outer_left->radius))outer_left=e;
            if(e->radius>map.b+matching && (!outer_right || e->radius<outer_right->radius))outer_right=e;
        }
        std::array<double,8> transport_a{},transport_b{};
        const double center=(map.a+map.b)*.5;
        const auto residual=[&](const EventMotion* e,int j) {
            return (e->dp[j]-left[j]-slope[j]*(e->radius-map.a))/((e->radius-map.a)*(e->radius-map.b));
        };
        for(int j=0;j<8;++j) {
            if(outer_left && outer_right) {
                const double a=residual(outer_left,j),b=residual(outer_right,j);
                transport_b[j]=(b-a)/(outer_right->radius-outer_left->radius);
                transport_a[j]=a+transport_b[j]*(center-outer_left->radius);
            } else if(outer_left || outer_right)transport_a[j]=residual(outer_left?outer_left:outer_right,j);
        }
        std::array<double,8> complex_a{},complex_b{};
        const auto* moving_complex=complex_pairs.size()==1 && complex_pairs[0].motion_valid?&complex_pairs[0]:nullptr;
        if(moving_complex) {
            const Complex z(moving_complex->center,moving_complex->scale),B=(z-map.a)*(z-map.b);
            for(int j=0;j<8;++j) {
                const Complex base=left[j]+slope[j]*(z-map.a)+B*(transport_a[j]+transport_b[j]*(z-center));
                const Complex residual=(moving_complex->motion[j]-base)/B;
                complex_a[j]=residual.real();complex_b[j]=residual.imag()/moving_complex->scale;
            }
        }
        shape_gradient_detail::RadiusAnchor anchor;
        for(const auto& node:nodes) {
            double R=node[0];
            // Hyperbolic nodes can round into an endpoint's certified box.
            // Stay on the proven interior side rather than asking Newton to
            // continue a root on the wrong side of a rounded fold.
            if(panel.band_topology()) {
                if(R<=panel.safe_lo())R=std::nextafter(panel.safe_lo(),map.b);
                if(R>=panel.safe_hi())R=std::nextafter(panel.safe_hi(),map.a);
            }
            auto next=std::lower_bound(seeds.begin(),seeds.end(),R,[](const auto* s,double r){return s->radius()<r;});
            const RadiusWorkspace<false>* seed=next==seeds.end()?seeds.back():*next;
            if(next!=seeds.begin() && std::abs((*std::prev(next))->radius()-R)<std::abs(seed->radius()-R))seed=*std::prev(next);
            const double distance=std::abs(seed->radius()-R);
            shape_gradient_detail::RadiusResult value;
            const int angular_level=std::max(seed->level(),minimum_angular);
            std::array<double,8>motion,node_slope;
            const double product=(R-map.a)*(R-map.b),product_r=2*R-map.a-map.b;
            for(int j=0;j<8;++j) {
                const double correction=transport_a[j]+transport_b[j]*(R-center);
                motion[j]=left[j]+slope[j]*(R-map.a)+product*correction;
                node_slope[j]=slope[j]+product_r*correction+product*transport_b[j];
                if(moving_complex) {
                    const double d=R-moving_complex->center,s2=moving_complex->scale*moving_complex->scale,den=d*d+2*s2;
                    const double factor=s2/den,factor_r=-2*d*s2/(den*den),T=complex_a[j]+complex_b[j]*d;
                    motion[j]+=product*T*factor;
                    node_slope[j]+=(product_r*T+product*complex_b[j])*factor+product*T*factor_r;
                }
            }
            const bool retained_band=panel.band_topology() && R>panel.safe_lo() && R<panel.safe_hi();
            bool completed=false;
            if(distance==0 || retained_band)
                completed=shape_gradient_detail::radius(R,p,seed->topology,limb>0,angular_level,motion,value,out,seed->radius(),&anchor,&pair_table,.05*trace.relative_tolerance);
            if(!completed) {
                auto topology=continued_topology(R,p,seed->topology,ptr.angular_options(),-1,panel.coefficient_cache());
                // Match RadiusWorkspace's local repair: an inherited root
                // can become a poor Newton anchor near a close pair. Count
                // roots again only at this failed radius, keeping the rest.
                if(!topology.completed) {
                    topology=angular_topology(R,p,ptr.angular_options(),panel.coefficient_cache());
                    ++out.global_radii;
                } else ++out.continued_radii;
                if(!topology.completed){out.reason="gradient_replay_topology";return out;}
                value={};
                if(!shape_gradient_detail::radius(R,p,topology,limb>0,angular_level,motion,value,out,R,&anchor,&pair_table,.05*trace.relative_tolerance)) {
                    return out;
                }
            }
            const double w0=node[1],wh=w0;
            out.uniform_flux+=w0*value.f0;out.limb_flux+=wh*value.fh;
            for(int j=0;j<8;++j){out.uniform[j]+=w0*(value.uniform[j]+node_slope[j]*value.f0);out.limb[j]+=wh*(value.limb[j]+node_slope[j]*value.fh);}
        }
    }
    out.completed=true;out.reason="converged_value_replay";return out;
}
} // namespace lcbinint::algebraic_boundary::triple
