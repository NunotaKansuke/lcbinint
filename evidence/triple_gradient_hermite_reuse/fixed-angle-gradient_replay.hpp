#pragma once
#include "radial_panel.hpp"
#include "gradient_angular_chart.hpp"
#include "gradient_radial_chart.hpp"
#include "gradient_hermite.hpp"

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
    double uniform_flux=0,limb_flux=0;
    std::size_t evaluations=0,quad_samples=0,continued_radii=0,global_radii=0;
    std::size_t reused_gradient_panels=0,reused_gradient_radii=0,geometry_checked_panels=0;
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
                     Endpoint& out,ShapeGradientResult& work) {
    const double initial=theta,eps=std::numeric_limits<double>::epsilon();
    bool resolved=false;Evaluation<true> jet{};Ray ray(p,R);double roundoff=0;
    for(int k=0;k<10;++k) {
        jet=ray.sample<false>(theta,roundoff);
        const double step=jet.phi/jet.dtheta;
        if(!std::isfinite(step) || std::abs(theta-initial)+std::abs(step)>.25*width)return false;
        theta-=step;
        if(std::abs(step)<32*eps*(1+std::abs(theta))) {resolved=true;break;}
    }
    if(resolved) {
        jet=ray.sample(theta,roundoff);++work.evaluations;
        resolved=std::isfinite(jet.dtheta) && roundoff<std::abs(jet.dtheta)*width*1e-7;
    }
    if(resolved) {
        out.theta=theta;out.radial_motion=-jet.dR/jet.dtheta;out.slope=jet.dtheta;
        for(int j=0;j<8;++j)out.motion[j]=-jet.dp[j]/jet.dtheta;
    } else {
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
                   bool with_limb,int level,const std::array<double,8>& motion,RadiusResult& out,ShapeGradientResult& work,double seed_radius,RadiusAnchor* anchor=nullptr) {
    const bool full=topology.roots.empty();Ray ray(p,R);
    RadiusAnchor next_anchor;next_anchor.radius=R;
    const bool nearby=anchor && anchor->count==topology.arcs.size() &&
        std::abs(R-anchor->radius)<std::abs(R-seed_radius);
    std::array<AngularArc,3> resolved_arcs{};std::size_t resolved_count=0;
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
        const double half=(hi.theta-lo.theta)*.5,mid=lo.theta+half;
        if(const auto chart=complex_arc_chart(ray,R,p,lo.theta,hi.theta,!full,motion,work)) {
            if(!chart->valid){work.reason="gradient_replay_angular_chart";return false;}
            out.fh+=chart->flux;
            for(int j=0;j<8;++j)out.limb[j]+=chart->gradient[j];
            continue;
        }
        const auto& rule=angular_rule_extended(level);const int m=1<<level;
        local_precision::Arc<true> precise;
        for(int k=1;k<m;++k) {
            const double x=rule.x[k-1],shape=full?1:(1-x)*(1+x),theta=mid+half*x;
            double phi_error=0;const auto jet=ray.sample(theta,phi_error);++work.evaluations;
            std::array<double,8> tangent;double flux=0;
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
            // Differentiate the regularized endpoint map. Value and tangent
            // use the same second-kind nodes; only the tangent replay carries
            // endpoint/radial motion and its conditional precision repair.
            const double weight=full?rule.w[k-1]:rule.norm_w[k-1];
            out.fh+=weight*flux;
            for(int j=0;j<8;++j)out.limb[j]+=weight*tangent[j];
        }
    }
    if(anchor)*anchor=next_anchor;
    return true;
}
// Validate the primal boundary interpolation against the original equation.
// This uses spatial jets only; no parameter derivatives decide acceptance.
inline bool hermite_boundary_resolved(const RadialPanel<false>& panel,const Geometry& p,bool with_limb) {
    const bool weighted=panel.weighted_radial();const auto& map=panel.radial_map();
    const auto& h=hermite_rule(panel.level(),weighted);const std::size_t n=h.x.size();
    using Curves=std::array<std::array<double,4>,3>;std::vector<Curves> values(n);
    const auto& first=panel.retained_radii()[1<<(8-panel.level())];if(!first)return false;
    std::size_t count=0;bool full=first->topology.roots.empty();
    using Intensity=std::array<std::array<double,2>,27>;
    std::vector<Intensity> intensities(with_limb?n:0);
    auto angles=fejer_rule(3).x;
    if(full){angles.push_back(-1);angles.push_back(1);}
    for(std::size_t k=0;k<n;++k) {
        const auto& seed=panel.retained_radii()[int(k+1)<<(8-panel.level())];
        if(!seed)return false;const auto& topology=seed->topology;
        if(k==0){count=topology.arcs.size();full=topology.roots.empty();}
        if(count>3 || topology.arcs.size()!=count || full!=topology.roots.empty())return false;
        if(full && !with_limb)continue;
        const double x=h.x[k],shape=(1-x)*(1+x),scale=weighted?std::sqrt(shape):1;
        const auto mapped=weighted?FoldRadialMap{map.a,map.b,false,false}(x):map(x);
        Ray ray(p,seed->radius());
        for(std::size_t j=0;j<count;++j) {
            auto arc=topology.arcs[j];
            // Canonical arc ordering can rotate across the angular seam.
            // Use the first radius as a continuous anchor and match modulo 2pi.
            if(k) {
                const double target=values[0][j][0],mid=(arc.lo+arc.hi)*.5;
                const double shift=2*std::acos(-1.)*std::round((target-mid)/(2*std::acos(-1.)));
                arc.lo+=shift;arc.hi+=shift;
            }
            const double width=arc.hi-arc.lo;double lr=0,hr=0;
            if(!full) {
                double error=0;const auto lo=ray.sample<false>(arc.lo,error),hi=ray.sample<false>(arc.hi,error);
                if(!(lo.dtheta>0 && hi.dtheta<0))return false;
                lr=-lo.dR/lo.dtheta;hr=-hi.dR/hi.dtheta;
            }
            const double mean=(arc.lo+arc.hi)*.5,half=width*.5;
            values[k][j]={mean,mapped[1]*(lr+hr)*.5,half/scale,
                mapped[1]*(hr-lr)*.5/scale+(weighted?half*x/(shape*scale):0)};
            if(with_limb)for(std::size_t a=0;a<angles.size();++a) {
                const double t=angles[a],theta=mean+half*t;
                double error=0;const auto field=ray.sample<false>(theta,error);
                if(!(field.phi>0 && error<tangent_phi_roundoff*field.phi))return false;
                const double theta_x=mapped[1]*((lr+hr)*.5+t*(hr-lr)*.5);
                const double radial_shape=weighted?shape:1;
                const double root=std::sqrt(field.phi/radial_shape);
                intensities[k][j*angles.size()+a]={root,
                    ((field.dR*mapped[1]+field.dtheta*theta_x)/radial_shape+(weighted?2*x*field.phi/(shape*shape):0))/(2*root)};
            }
        }
    }
    if(full && !with_limb)return true;
    for(const auto& witness:h.witnesses) {
        const auto mapped=weighted?FoldRadialMap{map.a,map.b,false,false}(witness.x):map(witness.x);
        const double scale=weighted?std::sqrt((1-witness.x)*(1+witness.x)):1;Ray ray(p,mapped[0]);
        for(std::size_t j=0;j<count;++j) {
            double mean=0,half=0;
            for(std::size_t k=0;k<n;++k){const auto& c=values[k][j];mean+=witness.value[k]*c[0]+witness.derivative[k]*c[1];half+=witness.value[k]*c[2]+witness.derivative[k]*c[3];}
            half*=scale;if(!(half>0))return false;
            double unused=0;if(!(ray.sample<false>(mean,unused).phi>0))return false;
            if(with_limb)for(std::size_t a=0;a<angles.size();++a) {
                double predicted=0;
                for(std::size_t k=0;k<n;++k) {
                    const auto& c=intensities[k][j*angles.size()+a];
                    predicted+=witness.value[k]*c[0]+witness.derivative[k]*c[1];
                }
                const double radial_shape=weighted?(1-witness.x)*(1+witness.x):1;
                double error=0;const auto field=ray.sample<false>(mean+half*angles[a],error);
                if(!(field.phi>0 && std::abs(predicted*std::sqrt(radial_shape)-std::sqrt(field.phi))+error/std::sqrt(field.phi)<1e-6*std::sqrt(field.phi)))return false;
            }
            if(full)continue;
            for(int sign:{-1,1}) {
                double error=0;const auto jet=ray.sample<false>(mean+sign*half,error);
                // Match the endpoint implementation's geometric meaning:
                // residual / angular slope is an angular displacement.
                if(!(std::abs(jet.phi)+error<1e-6*std::abs(jet.dtheta)*2*half))return false;
            }
        }
    }
    return true;
}
struct HermiteRadius {
    double flux=0,radial_flux=0,limb_flux=0,radial_limb_flux=0;
    std::array<double,8> gradient{},radial_gradient{},limb_gradient{},radial_limb_gradient{};
};
inline bool uniform_hermite_radius(double R,const Geometry& p,const AngularTopology& topology,
        const std::array<double,8>& velocity,const std::array<double,8>& slope,
        HermiteRadius& out,ShapeGradientResult& work,bool with_limb=false,int angular_level=4) {
    const bool full=topology.roots.empty();
    for(const auto& arc:topology.arcs) {
        double width=arc.hi-arc.lo,width_r=0;
        std::array<double,8> width_p{},width_rp{};
        Endpoint ends[2];ends[0].theta=arc.lo;ends[1].theta=arc.hi;
        std::array<std::array<double,8>,2> angle_p{},angle_rp{};
        if(!full) {
            const auto quad_before=work.quad_samples;
            if(!endpoint(R,p,arc.lo,width,ends[0],work) || !endpoint(R,p,arc.hi,width,ends[1],work))return false;
            if(work.quad_samples!=quad_before)return false;
            if(!(ends[0].slope>0 && ends[1].slope<0))return false;
            width=ends[1].theta-ends[0].theta;
            for(int side=0;side<2;++side) {
                const auto j=polar_mixed(R,ends[side].theta,p);++work.evaluations;
                const double tr=-j.r/j.t,sign=side?1:-1;
                width_r+=sign*tr;
                for(int k=0;k<8;++k) {
                    const double tp=-(j.p[k]+j.r*velocity[k])/j.t;
                    const double tpr=-(j.rp[k]+j.tp[k]*tr+(j.rr+j.rt*tr)*velocity[k]+j.r*slope[k]+(j.rt+j.tt*tr)*tp)/j.t;
                    width_p[k]+=sign*tp;width_rp[k]+=sign*tpr;angle_p[side][k]=tp;angle_rp[side][k]=tpr;
                }
            }
        }
        const double flux=R*width,fr=width+R*width_r;
        out.flux+=flux;out.radial_flux+=fr;
        for(int k=0;k<8;++k) {
            out.gradient[k]+=velocity[k]*width+R*width_p[k]+slope[k]*flux;
            out.radial_gradient[k]+=slope[k]*width+velocity[k]*width_r+width_p[k]+R*width_rp[k]+slope[k]*fr;
        }
        if(with_limb) {
            const double lo=ends[0].theta,hi=ends[1].theta,half=(hi-lo)*.5;
            const double br=width_r/width;Ray ray(p,R);
            const auto accumulate=[&](double theta,double weight) {
                const auto q=polar_mixed(R,theta,p);++work.evaluations;
                if(!(q.phi>0 && q.roundoff<tangent_phi_roundoff*q.phi))return false;
                const double x=(theta-lo)/width,root=std::sqrt(q.phi);
                const double b=ends[0].radial_motion*(1-x)+ends[1].radial_motion*x;
                const double qr=q.r+q.t*b,root_r=qr/(2*root);
                const double flux=R*root,fr=root+R*root_r+flux*br;
                out.limb_flux+=weight*flux;out.radial_limb_flux+=weight*fr;
                for(int k=0;k<8;++k) {
                    const double qp=q.p[k]+q.r*velocity[k];
                    const double qrp=q.rp[k]+q.tp[k]*b+(q.rr+q.rt*b)*velocity[k]+q.r*slope[k];
                    const double root_p=qp/(2*root),root_rp=qrp/(2*root)-qr*qp/(4*root*root*root);
                    const double gp=velocity[k]*root+R*root_p;
                    const double grp=slope[k]*root+velocity[k]*root_r+root_p+R*root_rp+gp*br;
                    out.limb_gradient[k]+=weight*(gp+slope[k]*flux);
                    out.radial_limb_gradient[k]+=weight*(grp+slope[k]*fr);
                }
                return true;
            };
            if(const auto chart=complex_arc_geometry(ray,R,p,lo,hi,!full,work)) {
                if(!chart->valid)return false;
                for(const auto& node:chart->nodes)if(!accumulate(node.theta,node.jac*node.weight))return false;
            } else {
                const int level=full?angular_level:std::max(angular_level,5),m=1<<level;
                const auto& angular=angular_rule_extended(level);
                for(int k=1;k<m;k+=(full?1:2)) {
                    const double x=angular.x[k-1],shape=(1-x)*(1+x);
                    const double weight=full?angular.w[k-1]:2*std::acos(-1.)/m*std::sqrt(shape);
                    if(!accumulate(lo+half*(1+x),half*weight))return false;
                }
            }
        }
    }
    return std::isfinite(out.flux) && std::all_of(out.radial_gradient.begin(),out.radial_gradient.end(),[](double x){return std::isfinite(x);});
}
} // namespace shape_gradient_detail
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
                if(!shape_gradient_detail::uniform_hermite_radius(R,p,seed->topology,velocity,slope,value,piece,limb>0,std::max(seed->level(),minimum_angular))){valid=false;break;}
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
        const auto& rule=shape_gradient_detail::gauss_rule(level==6?24:std::max(12,1<<(level-1)));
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
            std::array<double,8>motion;for(int j=0;j<8;++j)motion[j]=left[j]+slope[j]*(R-map.a);
            const bool retained_band=panel.band_topology() && R>panel.safe_lo() && R<panel.safe_hi();
            bool completed=false;
            if(distance==0 || retained_band)
                completed=shape_gradient_detail::radius(R,p,seed->topology,limb>0,angular_level,motion,value,out,seed->radius(),&anchor);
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
                if(!shape_gradient_detail::radius(R,p,topology,limb>0,angular_level,motion,value,out,R,&anchor)) {
                    return out;
                }
            }
            const double w0=node[1],wh=w0;
            out.uniform_flux+=w0*value.f0;out.limb_flux+=wh*value.fh;
            for(int j=0;j<8;++j){out.uniform[j]+=w0*(value.uniform[j]+slope[j]*value.f0);out.limb[j]+=wh*(value.limb[j]+slope[j]*value.fh);}
        }
    }
    out.completed=true;out.reason="converged_value_replay";return out;
}
} // namespace lcbinint::algebraic_boundary::triple
