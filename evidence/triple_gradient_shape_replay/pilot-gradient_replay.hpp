#pragma once
#include "radial_panel.hpp"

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
    std::vector<Panel> panels;
};
struct ShapeGradientResult {
    std::array<double,8> uniform{},limb{};
    std::size_t evaluations=0,quad_samples=0,continued_radii=0;
    bool completed=false;
    const char* reason="gradient_replay_incomplete";
};
namespace shape_gradient_detail {
struct Ray {
    const Geometry& p;
    double R,primary,radial,rho2;
    Ray(const Geometry& geometry,double radius):p(geometry),R(radius),
        primary((1-p.m1-p.m2)/R),radial(R-primary),rho2(p.rho*p.rho){}
    Evaluation<true> sample(double theta,double& phi_error)const {
        const Complex w(std::cos(theta),std::sin(theta)),z=R*w;
        const Complex i0=w/R,i1=inverse_conjugate(z-Complex(p.a,0)),
            i2=inverse_conjugate(z-Complex(p.bx,p.by));
        const Complex g=radial*w-Complex(p.X,p.Y)-p.m1*i1-p.m2*i2;
        const double norm=std::norm(g),eps=std::numeric_limits<double>::epsilon();
        const double deflection=primary+p.m1*std::abs(i1)+p.m2*std::abs(i2);
        const double delta=32*eps*(R+std::hypot(p.X,p.Y)+deflection);
        phi_error=(2*std::abs(g)*delta+delta*delta)/rho2+16*eps*(1+norm/rho2);
        const auto derivative=[&](Complex dg){return -2*std::real(std::conj(g)*dg)/rho2;};
        Evaluation<true> out{};out.phi=1-norm/rho2;
        out.dp={derivative(-1.),derivative(Complex(0,-1)),2*norm/(rho2*p.rho),
            derivative(i0-i1),derivative(i0-i2),derivative(-p.m1*i1*i1),
            derivative(-p.m2*i2*i2),derivative(Complex(0,1)*p.m2*i2*i2)};
        return out;
    }
};
struct Endpoint {double theta=0;std::array<double,8> motion{};};
inline bool endpoint(double R,const Geometry& p,double theta,double width,
                     Endpoint& out,ShapeGradientResult& work) {
    const double initial=theta,eps=std::numeric_limits<double>::epsilon();
    bool resolved=false;Evaluation<true> jet{};
    for(int k=0;k<10;++k) {
        jet=evaluate<true>(R,theta,p);++work.evaluations;
        const double step=jet.phi/jet.dtheta;
        if(!std::isfinite(step) || std::abs(theta-initial)+std::abs(step)>.25*width)break;
        theta-=step;
        if(std::abs(step)<32*eps*(1+std::abs(theta))) {resolved=true;break;}
    }
    if(resolved) {
        jet=evaluate<true>(R,theta,p);++work.evaluations;
        const auto bound=evaluate<false,true>(R,theta,p);
        resolved=std::isfinite(jet.dtheta) &&
            bound.roundoff<std::abs(jet.dtheta)*width*1e-7;
    }
    if(resolved) {
        out.theta=theta;
        for(int j=0;j<8;++j)out.motion[j]=-jet.dp[j]/jet.dtheta;
    } else {
        // Upgrade only the unresolved endpoint; the primal proof and every
        // other radius stay retained. No broad small-arc quad threshold.
        using Q=local_precision::Q;Q refined;
        if(!local_precision::endpoint(R,initial,p,refined))return false;
        const auto q=local_precision::evaluate<true>(Q(R),refined,p);
        ++work.quad_samples;++work.evaluations;
        if(q.dtheta==0 || !finiteq(q.dtheta))return false;
        out.theta=double(refined);
        for(int j=0;j<8;++j)out.motion[j]=double(-q.dp[j]/q.dtheta);
    }
    return std::all_of(out.motion.begin(),out.motion.end(),[](double x){return std::isfinite(x);});
}
struct RadiusResult {std::array<double,8> uniform{},limb{};};
inline bool radius(double R,const Geometry& p,const AngularTopology& topology,
                   bool with_limb,int level,RadiusResult& out,ShapeGradientResult& work) {
    const bool full=topology.roots.empty();Ray ray(p,R);
    for(const auto& arc:topology.arcs) {
        Endpoint lo,hi;lo.theta=arc.lo;hi.theta=arc.hi;
        if(!full) {
            const double width=arc.hi-arc.lo;
            if(!endpoint(R,p,arc.lo,width,lo,work) || !endpoint(R,p,arc.hi,width,hi,work))return false;
            for(int j=0;j<8;++j)out.uniform[j]+=R*(hi.motion[j]-lo.motion[j]);
        }
        if(!with_limb)continue;
        const double half=(hi.theta-lo.theta)*.5,mid=lo.theta+half;
        const auto& rule=angular_rule_extended(level);const int m=1<<level;
        for(int k=1;k<m;k+=(full?1:2)) {
            const double x=rule.x[k-1],shape=full?1:(1-x)*(1+x),theta=mid+half*x;
            double phi_error=0;const auto jet=ray.sample(theta,phi_error);++work.evaluations;
            std::array<double,8> tangent;
            if(!(jet.phi>0) || phi_error>1e-7*jet.phi) {
                using Q=local_precision::Q;
                const auto q=local_precision::evaluate<true>(Q(R),Q(theta),p);++work.quad_samples;
                if(!(q.phi>0) || !finiteq(q.phi))return false;
                const Q factor=Q(R)*Q(half)/(2*sqrtq(q.phi/Q(shape)));
                for(int j=0;j<8;++j)tangent[j]=double(factor*q.dp[j]);
            } else {
                const double factor=R*half/(2*std::sqrt(jet.phi/shape));
                for(int j=0;j<8;++j)tangent[j]=factor*jet.dp[j];
            }
            // d sqrt(phi) = dphi/(2 sqrt(phi)): first-kind angular weight.
            // Its odd nodes are already in the primal second-kind rule.
            const double weight=full?rule.w[k-1]:2*std::acos(-1.)/m;
            for(int j=0;j<8;++j)out.limb[j]+=weight*tangent[j];
        }
    }
    return true;
}
} // namespace shape_gradient_detail
inline ShapeGradientResult replay_shape_gradient(const Geometry& p,double limb,
                                                 const ValueIntegralTrace& trace) {
    ShapeGradientResult out;
    for(const auto& ptr:trace.panels) {
        const auto& panel=*ptr.primal;const auto& map=panel.radial_map();
        const bool weighted=panel.weighted_radial();
        const int level=std::max(panel.level(),4),m=1<<level;
        const auto& rule=fejer_rule(level);
        for(int k=1;k<m;k+=(weighted && limb==0?2:1)) {
            const double x=rule.x[k-1],shape=(1-x)*(1+x);
            const auto mapped=weighted?FoldRadialMap{map.a,map.b,false,false}(x):map(x);
            const double R=mapped[0];
            const RadiusWorkspace<false>* seed=nullptr;double distance=INFINITY;
            for(const auto& retained:panel.retained_radii())if(retained && std::abs(retained->radius()-R)<distance) {
                seed=retained.get();distance=std::abs(retained->radius()-R);
            }
            if(!seed)return out;
            AngularTopology continued;
            const AngularTopology* topology=&seed->topology;
            if(distance!=0) {
                continued=continued_topology(R,p,*topology,ptr.angular_options(),-1,panel.coefficient_cache());
                if(!continued.completed){out.reason="gradient_replay_topology";return out;}
                topology=&continued;++out.continued_radii;
            }
            shape_gradient_detail::RadiusResult value;
            const int angular_level=std::max(seed->level(),5);
            if(!shape_gradient_detail::radius(R,p,*topology,limb>0,angular_level,value,out)) {
                out.reason="gradient_replay_endpoint";return out;
            }
            const double w0=weighted?(k%2?2*std::acos(-1.)/m*std::sqrt(shape)*mapped[1]:0):rule.w[k-1]*mapped[1];
            const double wh=rule.w[k-1]*mapped[1];
            for(int j=0;j<8;++j){out.uniform[j]+=w0*value.uniform[j];out.limb[j]+=wh*value.limb[j];}
        }
    }
    out.completed=true;out.reason="converged_value_replay";return out;
}
} // namespace lcbinint::algebraic_boundary::triple
