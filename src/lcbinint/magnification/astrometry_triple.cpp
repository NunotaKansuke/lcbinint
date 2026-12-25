#include "astrometry.hpp"
#include <utility>
#include "algebraic_boundary/triple/local_precision.hpp"
#include "astrometry_vector.hpp"
#include "algebraic_boundary/triple/radial_events.hpp"
#include "algebraic_boundary/triple/regular_support.hpp"

namespace lcbinint::astrometry {
namespace {
namespace tr=algebraic_boundary::triple;
// Use extended precision only to propose a smaller event box. Require
// a fresh interval proof for both coordinates inside the original box.
bool refine_cut(tr::RadialEvent& e,const tr::Geometry& p) {
    if constexpr(std::numeric_limits<long double>::digits==64) {
        using namespace tr::event_detail;
        long double r=e.radius,t=e.coordinate;
        for(int i=0;i<5;++i) {
            const auto f=physical(r,t,p,e.reciprocal);
            if(!f)break;
            const auto det=f->r*f->tt-f->t*f->rt;
            if(!std::isfinite(det) || det==0)break;
            const auto dr=(-f->v*f->tt+f->t*f->t)/det,dt=(-f->r*f->t+f->rt*f->v)/det;
            r+=dr;t+=dt;
            if(!(r>=e.radius_lo && r<=e.radius_hi && t>=e.coordinate_lo && t<=e.coordinate_hi))break;
            if(std::abs(dr)+std::abs(dt)>2e-18L*(1+std::abs(r)+std::abs(t)))continue;
            constexpr double eps=32*std::numeric_limits<double>::epsilon();
            const double rd=double(r),td=double(t);
            const double rw=eps*(1+std::abs(rd)),tw=eps*(1+std::abs(td));
            const Box box{std::max(e.radius_lo,rd-rw),std::min(e.radius_hi,rd+rw),
                          std::max(e.coordinate_lo,td-tw),std::min(e.coordinate_hi,td+tw),e.reciprocal};
            const auto proof=prove_wide_center(box,p);
            if(proof.kind!=2)break;
            e={std::clamp(rd,proof.r.lo,proof.r.hi),std::clamp(td,proof.t.lo,proof.t.hi),
               proof.r.lo,proof.r.hi,e.reciprocal,proof.t.lo,proof.t.hi};
            return true;
        }
    }
    return tr::refine_event_center(e,p,true);
}

struct Boundary {
    double coordinate;
    std::array<double,8> motion{};
};

// Near a tangency, the double residual can be smaller than map
// roundoff while the inferred step already exceeds the root bracket.
template<int N>
Boundary precise_endpoint(const tr::Geometry& p,const Boundary& r,double seed) {
    using tr::local_precision::Q;
    const tr::local_precision::GradientRay ray(r.coordinate,p);
    Q theta=seed;
    for(int i=0;i<5;++i) {
        const auto v=ray.evaluate(theta);
        const Q step=v.phi/v.dtheta;
        if(!(fabsq(step)<=Q(1.e-9)))break;
        if(fabsq(step)<Q(1.e-23)) {
            Boundary result{double(theta)};
            for(int j=0;j<N;++j)
                result.motion[j]=-double((v.dp[j]+v.dR*r.motion[j])/v.dtheta);
            return result;
        }
        theta-=step;
    }
    throw std::runtime_error("unresolved astrometric arc endpoint");
}

template<int N>
Boundary endpoint(const tr::Geometry& p,const Boundary& r,double angle,bool full) {
    if(full)return {angle};
    const double seed=angle;
    auto v=tr::evaluate<true>(r.coordinate,angle,p);
    for(int i=0;i<2;++i) {
        const double step=v.phi/v.dtheta;
        if(!(std::abs(step)<=1.e-10) || std::abs(v.dtheta)<1.e-4)
            return precise_endpoint<N>(p,r,seed);
        if(angle-step==angle)break;
        angle-=step;
        v=tr::evaluate<true>(r.coordinate,angle,p);
    }
    Boundary result{angle};
    for(int j=0;j<N;++j)result.motion[j]=-(v.dp[j]+v.dR*r.motion[j])/v.dtheta;
    return result;
}

#ifdef LCBININT_ASTRO_VECTOR
#pragma GCC push_options
#pragma GCC target("avx512f")
#pragma GCC optimize("fp-contract=off")
// Sum the new odd nodes of a cosine-transformed limb rule. Each lane
// carries a direction and its two first moments, with the same physical
// tangent as the scalar rule. At order eight the last lane has zero weight.
template<int N>
bool limb_group(const tr::Geometry& p,const Boundary& r,const Boundary& a,
                const Boundary& b,int n,Z middle,Packet<N>& sum,Packet<N>& coarse) {
    using namespace packed;
    struct Node {double x,y;};
    static const auto table=[] {
        std::array<Node,64> t{};
        for(int i=1;i<64;++i)t[i]={-.5*std::cos(i*pi/64),.5*std::sin(i*pi/64)};
        return t;
    }();
    const double width=b.coordinate-a.coordinate,R=r.coordinate,ir2=1./(p.rho*p.rho);
    const auto mass=p.masses();
    const auto pole=p.lenses();
    for(int first=1;first<n;first+=16) {
        V u,sine;
        for(int j=0;j<8;++j) {
            const int k=(first+(n==8?j:2*j))*(64/n);
            const auto& q=table[k==64?0:k];
            u[j]=q.x;sine[j]=q.y;
        }
        // |angle - middle| <= 1/2. The first omitted Taylor terms are
        // bounded by 0.5^15/15! for sine and 0.5^16/16! for cosine.
        const V x=width*u,x2=x*x;
        const V sn=x*(1.+x2*(-1./6+x2*(1./120+x2*(-1./5040+x2*(1./362880
                    +x2*(-1./39916800+x2/6227020800.))))));
        const V cs=1.+x2*(-.5+x2*(1./24+x2*(-1./720+x2*(1./40320+x2*(-1./3628800
                    +x2*(1./479001600-x2/87178291200.))))));
        const C dir=C(middle)*C(cs,sn),z=R*dir;
        C g=z-C(Z(p.X,p.Y)),h[3],square[3];
        for(int j=0;j<3;++j) {
            h[j]=inv_conj(z-C(pole[j]));
            g=g-mass[j]*h[j];
            if constexpr(N)square[j]=mass[j]*h[j]*h[j];
        }
        const V g2=norm(g)*ir2,phi=1.-g2;
        if(!positive(phi))return false;
        const V w=width*sine*_mm512_sqrt_pd(phi);
        // At n=8 lanes 1,3,5 are the interior nodes of the four-panel
        // rule. Both endpoints vanish after the cosine substitution.
        auto add=[&](int j,V term) __attribute__((always_inline,target("avx512f"))) {
            sum[j]+=_mm512_reduce_add_pd(term);
            if(n==8)coarse[j]=_mm512_mask_reduce_add_pd(0x2a,term)*(pi/4);
        };
        add(0,w);
        add(1,w*z.x);
        add(2,w*z.y);
        if constexpr(N) {
            const C shear=square[0]+square[1]+square[2];
            const V dt=-dot(g,times_i(z-conj(z)*shear))*ir2;
            const V dr=-dot(g,dir+conj(dir)*shear)*ir2;
            const V dp[]={g.x*ir2,g.y*ir2,g2/p.rho,dot(g,h[1]-h[0])*ir2,
                dot(g,h[2]-h[0])*ir2,dot(g,square[1])*ir2,dot(g,square[2])*ir2,
                -dot(g,times_i(square[2]))*ir2};
            const V factor=w/phi;
            for(int j=0;j<N;++j) {
                const double dw=b.motion[j]-a.motion[j];
                const V angle=a.motion[j]+(.5+u)*dw;
                const V d=_mm512_fmadd_pd(factor,_mm512_fmadd_pd(dt,angle,
                    _mm512_fmadd_pd(dr,_mm512_set1_pd(r.motion[j]),dp[j])),w*(dw/width));
                const C dm=z*C(d+w*(r.motion[j]/R),w*angle);
                add(3*j+3,d);
                add(3*j+4,dm.x);
                add(3*j+5,dm.y);
            }
        }
    }
    return true;
}
#pragma GCC pop_options
#endif

// At a faint image an arc can span only a few representable angles.
// If the embedded limb rule stalls, reconstruct both roots and transport
// them at higher precision before forming the small difference in phi.
template<int N>
Packet<N> narrow_limb(const tr::Geometry& p,const Boundary& r,double a,double b,
                      double tol,Work& work) {
    using tr::local_precision::Q;
    const tr::local_precision::GradientRay ray(r.coordinate,p);
    auto refine=[&](Q theta,std::array<Q,N>& motion) {
        for(int i=0;i<4;++i) {
            const auto v=ray.evaluate(theta);
            const Q step=v.phi/v.dtheta;
            if(!finiteq(step) || fabsq(step)>.125*(b-a))
                throw std::runtime_error("unresolved narrow arc endpoint");
            if(theta-step==theta)break;
            theta-=step;
        }
        const auto v=ray.evaluate(theta);
        if(!(fabsq(v.phi/v.dtheta)<Q(1.e-25)))
            throw std::runtime_error("unresolved narrow arc root");
        for(int j=0;j<N;++j)motion[j]=-(v.dp[j]+v.dR*r.motion[j])/v.dtheta;
        return theta;
    };
    std::array<Q,N> left{},right{};
    const Q lo=refine(a,left),hi=refine(b,right),width=hi-lo;
    if(!(width>0))throw std::runtime_error("collapsed narrow arc");
    auto sample=[&](double t) {
        const Q f=.5*(1-std::cos(t)),theta=lo+f*width;
        const auto v=ray.evaluate(theta);
        if(!(v.phi>0))throw std::runtime_error("unresolved narrow limb sample");
        const double w=.5*std::sin(t)*double(width)*std::sqrt(double(v.phi));
        const Z z=std::polar(r.coordinate,double(theta));
        Packet<N> q;
        q.set(0,w,w*z);
        for(int j=0;j<N;++j) {
            const Q dw=right[j]-left[j],dt=left[j]+f*dw;
            const double d=w*double(dw/width+.5*(v.dp[j]+v.dR*r.motion[j]+v.dtheta*dt)/v.phi);
            q.set(j+1,d,z*Z(d+w*r.motion[j]/r.coordinate,w*double(dt)));
        }
        return q;
    };
    return integrate<N>(sample,tol*double(width),work);
}

// Integrate each uniform arc exactly. Only the square-root part of a
// linear limb profile needs angular samples. Transport both arc endpoints
// so that the integrable limb singularity is removed before differentiation.
template<int N>
Packet<N> arc_integral(const tr::Geometry& p,const Boundary& r,Boundary a,Boundary b,
                       double limb,double tol,Work& work) {
    const double R=r.coordinate,width=b.coordinate-a.coordinate;
    if(!(width>0.))throw std::runtime_error("collapsed astrometric arc");
    const Z za=std::polar(R,a.coordinate),zb=std::polar(R,b.coordinate);
    const Z middle=std::polar(1.,a.coordinate+.5*width);
    const Z moment=R*2*std::sin(.5*width)*middle;
    Packet<N> arc;
    arc.set(0,width*(1-limb),moment*(1-limb));
    for(int j=0;j<N;++j)arc.set(j+1,(b.motion[j]-a.motion[j])*(1-limb),
        (moment*(r.motion[j]/R)+zb*b.motion[j]-za*a.motion[j])*(1-limb));
    if(limb==0.)return arc;
    auto sample=[&](double t,bool* unresolved=nullptr) {
        const double f=.5*(1-std::cos(t)),theta=a.coordinate+f*width;
        const auto v=tr::evaluate<(N!=0)>(R,theta,p);
        if(!(v.phi>0.)) {
            if(!unresolved)throw std::runtime_error("unresolved triple limb sample");
            *unresolved=true;
            return Packet<N>{};
        }
        const double w=.5*std::sin(t)*width*std::sqrt(v.phi);
        const Z z=std::polar(R,theta);
        Packet<N> q;
        q.set(0,w,w*z);
        if constexpr(N)for(int j=0;j<N;++j) {
            const double dw=b.motion[j]-a.motion[j],dt=a.motion[j]+f*dw;
            const double d=w*(dw/width+.5*(v.dp[j]+v.dR*r.motion[j]+v.dtheta*dt)/v.phi);
            q.set(j+1,d,z*Z(d+w*r.motion[j]/R,w*dt));
        }
        return q;
    };
    // The cosine substitution makes the limb integrand even at both
    // ends of a bounded arc. Halve the spacing and reuse every old node.
    // A full circle has no limb endpoints and uses the general rule.
    if(width<2*pi) {
        Packet<N> sum,previous;
        for(int n=8;n<=64;n*=2) {
            const double step=pi/n;
#ifdef LCBININT_ASTRO_VECTOR
            if(width<=1. && packed::available()) {
                work.count(n==8?7:n/2);
                if(!limb_group(p,r,a,b,n,middle,sum,previous))break;
            } else
#endif
            {
                bool unresolved=false;
                for(int k=1;k<n && !unresolved;k+=(n==8?1:2)) {
                    work.count();
                    const auto term=sample(k*step,&unresolved);
                    sum.add(term);
                    if(n==8 && k%2==0)previous.add(term,pi/4);
                }
                if(unresolved)break;
            }
            Packet<N> value;
            value.add(sum,step);
            bool done=true;
            for(size_t j=0;j<value.v.size();++j) {
                const double diff=std::abs(value[j]-previous[j]);
                if(!(diff<=tol*(width+std::abs(value[j]))))done=false;
                value.error[j]=2*diff;
            }
            if(done){arc.add(value,limb);return arc;}
            previous=value;
        }
    }
    if(width<1.e-4)
        arc.add(narrow_limb<N>(p,r,a.coordinate,b.coordinate,tol,work),limb);
    else arc.add(integrate<N>(sample,tol*width,work),limb);
    return arc;
}
}

static thread_local tr::PreparedRegularSupport support;
std::pair<double,int> triple_clearance(const double* x,double target) {
    return support.caustic_clearance({x[0],x[1],x[2],x[3],x[4],x[5],x[6],x[7]},target);
}

template<int N> Packet<N> triple_disk(const double* x,double limb,double tol,Work& work) {
    const tr::Geometry p{x[0],x[1],x[2],x[3],x[4],x[5],x[6],x[7]};
    work.method=Method::angular;
    auto plan=tol>=1.e-6?support.plan(p,1.e-4,1000000,false,true):
        tr::projected_radial_event_plan(p,1000000,0.);
    if(!plan.excluded_images.empty() || plan.unisolated_folds)plan.completed=false;
    if(!plan.completed)plan=tr::radial_event_plan(p,1000000);
    if(!plan.completed || !plan.excluded_images.empty() || plan.unisolated_folds)
        throw std::runtime_error(plan.reason);
    std::vector<Boundary> cuts;
    for(auto e:plan.events) {
        if(!refine_cut(e,p))throw std::runtime_error("radial event precision");
        Boundary b{e.radius};
        if constexpr(N) {
            const double theta=(e.reciprocal?pi:0.)+2*std::atan(e.coordinate);
            const auto v=tr::evaluate<true>(e.radius,theta,p);
            if(std::abs(v.dR)*p.rho<1e-9)work.regular=false;
            else for(int j=0;j<N;++j)b.motion[j]=-v.dp[j]/v.dR;
        }
        cuts.push_back(b);
    }
    std::sort(cuts.begin(),cuts.end(),[](auto a,auto b){return a.coordinate<b.coordinate;});
    tr::AngularCoefficientCache cache(p);
    cache.lens_context=plan.lens_context;
    tr::AngularOptions opts;
    // A wider certified bracket is sufficient for counting. Refine the
    // endpoint on the physical equation before taking a moment or tangent.
    opts.uniform_shortcuts=true;
    opts.endpoint_tolerance=std::min(1.e-10,tol*.01);
    Packet<N> total;
    for(size_t i=1;i<cuts.size();++i) {
        const auto a=cuts[i-1],b=cuts[i];
        const double width=b.coordinate-a.coordinate;
        if(width==0.){work.regular=false;continue;}
        auto seed=tr::angular_topology(a.coordinate+.5*width,p,opts,&cache);
        if(!seed.completed)throw std::runtime_error(seed.reason);
        if(seed.arcs.empty())continue;
        const double scale=.5*width/(pi*p.rho*p.rho*(1.-limb/3.));
        auto sample=[&](double t) {
            const double f=.5*(1-std::cos(t)),R=a.coordinate+f*width;
            Boundary r{R};
            for(int j=0;j<N;++j)r.motion[j]=a.motion[j]+f*(b.motion[j]-a.motion[j]);
            auto arcs=tr::continued_topology(R,p,seed,opts,int(seed.roots.size()),&cache);
            if(!arcs.completed)arcs=tr::angular_topology(R,p,opts,&cache);
            if(!arcs.completed || arcs.roots.size()!=seed.roots.size())
                throw std::runtime_error("unresolved triple angular topology");

            Packet<N> result;
            for(auto arc:arcs.arcs) {
                const auto lo=endpoint<N>(p,r,arc.lo,arcs.roots.empty());
                const auto hi=endpoint<N>(p,r,arc.hi,arcs.roots.empty());
                result.add(arc_integral<N>(p,r,lo,hi,limb,tol,work));
            }
            seed=std::move(arcs);
            for(int j=0;j<N;++j) {
                const double stretch=(b.motion[j]-a.motion[j])/width+r.motion[j]/R
                    -(j==2?2/p.rho:0.);
                for(int k=0;k<3;++k) {
                    result[3*j+3+k]+=stretch*result[k];
                    result.error[3*j+3+k]+=std::abs(stretch)*result.error[k];
                }
            }
            Packet<N> out;
            out.add(result,scale*R*std::sin(t));
            return out;
        };
        total.add(integrate<N>(sample,tol,work));
    }
    normalize(total);
    return total;
}
template Packet<0> triple_disk(const double*,double,double,Work&);
template Packet<8> triple_disk(const double*,double,double,Work&);
} // namespace lcbinint::astrometry
