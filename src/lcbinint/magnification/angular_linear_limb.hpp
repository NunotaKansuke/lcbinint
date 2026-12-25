#pragma once
#include "astrometry_transpose.hpp"
#include <algorithm>
#include <array>
#include <boost/math/quadrature/gauss_kronrod.hpp>
#include <boost/math/quadrature/gauss.hpp>
#include <cmath>
#include <complex>
#include <limits>
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__)
#include <immintrin.h>
#endif
#include <type_traits>
#include <stdexcept>

namespace lcbinint::ray_experiment::linear_limb {

using Complex = std::complex<double>;
using Moments = std::array<double,6>;
using Motion = std::array<double,5>;

struct PairResult { Moments integral{},error{}; };
template<int Order> struct PairMoments {
    static_assert(Order==1 || Order==2);
    std::array<double,6*(Order+1)> integral{},error{};
};
template<int Order> using RadialResult=std::conditional_t<Order==0,PairResult,PairMoments<Order>>;

// Precompute everything shared by the radial samples of one occupied interval.
// In ray coordinates the source offset is g(r)=r-m/r-(1-m)/(r-a*e)-Z/e.
template<class Real,bool Centered=false> class RadialPairArithmetic {
    using Z=std::complex<Real>;
    Real lo_,hi_,width_,m_,n_,rho_,dm_,a_;
    // Constant across every sample and refinement of the radial pair.
    Real m_lo_,m_hi_,m_both_;
    // Keep the SIMD loops independent of the compiler's decision to
    // inline std::complex accessors across target attributes. In particular
    // GCC PGO can put scalar calls between adjacent AVX-512 operations.
    struct Components {
        Real re,im;
        Components()=default;
        explicit Components(Z v):re(v.real()),im(v.imag()) {}
        Z complex() const {return {re,im};}
    };
    Components at_lo_,e_,pole_,z_,end_offsets_,lo_pole_,hi_pole_,both_poles_,inv_lo_;
    double X_,Y_,q_;
    static Z reciprocal(Z v) {
        const Real d=std::norm(v);
        if(std::isnormal(d))return Z(v.real()/d,-v.imag()/d);
        return Real(1)/v;
    }

    // The divided differences of the lens map factor the two known
    // limb crossings, rho^2-|g(r)|^2 = (r-lo)(hi-r) * surface.
    // T can be one scalar or a pack of independent radial samples.
    template<class T>
    [[gnu::always_inline]] inline void surface(const T& ir,const T& vr,const T& vi,T& weight) const {
        const T lr=(1+m_lo_*ir)+(lo_pole_.re*vr-lo_pole_.im*vi);
        const T li=lo_pole_.re*vi+lo_pole_.im*vr;
        const T hr=(1+m_hi_*ir)+(hi_pole_.re*vr-hi_pole_.im*vi);
        const T hi=hi_pole_.re*vi+hi_pole_.im*vr;
        const T lhr=-m_both_*ir-(both_poles_.re*vr-both_poles_.im*vi);
        const T lhi=-(both_poles_.re*vi+both_poles_.im*vr);
        weight=(lr*hr+li*hi)+(end_offsets_.re*lhr+end_offsets_.im*lhi);
    }

    template<bool Gradient,class T>
    [[gnu::always_inline]] inline void moments(const T& r,const T& ir,const T& vr,const T& vi,
                        const T& cosine,const T& sine2,const T& root,const Motion& motion,
                        T (&out)[Gradient?6:1]) const {
        const T normalized=r/rho_;
        out[0]=normalized*width_*width_*sine2*root;
        if constexpr(Gradient) {
            // The sqrt-limb term vanishes at both moving boundaries.
            // dr in the cosine coordinate cancels its derivative singularity.
            const T shifted=r-m_*ir;
            T gx,gy;
            if constexpr(Centered) {
                // g(r) = g(lo) + (r-lo) g[lo,r]. Use the unrounded
                // displacement and the same divided difference as surface().
                const T dr=width_*(1+cosine);
                gx=at_lo_.re+dr*((1+m_lo_*ir)+(lo_pole_.re*vr-lo_pole_.im*vi));
                gy=at_lo_.im+dr*(lo_pole_.re*vi+lo_pole_.im*vr);
            } else {
                gx=(shifted-n_*vr)-z_.re;
                gy=-n_*vi-z_.im;
            }
            const T iv2r=vr*vr-vi*vi,iv2i=vr*vi+vi*vr;
            const T scale=normalized/root;
            const T dtheta=-(gx*(n_*r*iv2i)+gy*(shifted-n_*r*iv2r));
            const Real cs=e_.re,sn=e_.im;
            out[1]=scale*((cs*gx-sn*gy)+dtheta*motion[0]);
            out[2]=scale*((sn*gx+cs*gy)+dtheta*motion[1]);
            out[3]=scale*((gx*gx+gy*gy)/rho_+dtheta*motion[2]);
            out[4]=scale*(-dm_*(gx*((a_*cs-ir)+vr)+gy*(-a_*sn+vi))+dtheta*motion[3]);
            out[5]=scale*(n_*(gx*(cs+(cs*iv2r-sn*iv2i))+gy*(-sn+(sn*iv2r+cs*iv2i)))+
                          dtheta*motion[4]);
        }
    }

    template<bool Gradient>
    Moments at(double cosine,double sine2,const Motion& motion) const {
        const Real r=lo_+width_*(Real(1)+Real(cosine)),ir=1/r;
        const Z iv=cosine==-1. ? inv_lo_.complex() : reciprocal(r-pole_.complex());
        Real weight;
        surface(ir,iv.real(),iv.imag(),weight);
        if(!(weight>0.) || !std::isfinite(weight))
            throw std::runtime_error("unresolved weighted radial interval");
        Real values[Gradient?6:1];
        moments<Gradient>(r,ir,iv.real(),iv.imag(),Real(cosine),Real(sine2),std::sqrt(weight),motion,values);
        Moments result{};
        std::copy(std::begin(values),std::end(values),result.begin());
        return result;
    }

    using Lanes=std::array<double,8>;
    struct Nodes { Lanes cosine,sine2; };
    template<bool Gradient> using Samples=std::array<Lanes,Gradient?6:1>;
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__)
    // Match the scalar reciprocal for every normal pole distance. For
    // exceptional distances use the scaled std::complex division in at().
    template<bool Gradient>
    __attribute__((target("avx512f"),optimize("fp-contract=off")))
    bool packed_samples(const Nodes& nodes,const Motion& motion,Samples<Gradient>& out) const {
        using V=__m512d;
        const V cosine=_mm512_loadu_pd(nodes.cosine.data()),sine2=_mm512_loadu_pd(nodes.sine2.data());
        const V r=lo_+width_*(1.+cosine),ir=1./r,u=r-pole_.re;
        const V d=u*u+pole_.im*pole_.im;
        if(_mm512_cmp_pd_mask(d,_mm512_set1_pd(std::numeric_limits<double>::min()),_CMP_GE_OQ)!=255 ||
           _mm512_cmp_pd_mask(d,_mm512_set1_pd(std::numeric_limits<double>::max()),_CMP_LE_OQ)!=255)return false;
        const V vr=u/d,vi=pole_.im/d;
        V surf;
        surface(ir,vr,vi,surf);
        if(_mm512_cmp_pd_mask(surf,_mm512_setzero_pd(),_CMP_GT_OQ)!=255 ||
           _mm512_cmp_pd_mask(surf,_mm512_set1_pd(std::numeric_limits<double>::max()),_CMP_LE_OQ)!=255)return false;
        V values[Gradient?6:1];
        moments<Gradient>(r,ir,vr,vi,cosine,sine2,_mm512_sqrt_pd(surf),motion,values);
        for(int k=0;k<(Gradient?6:1);++k)_mm512_storeu_pd(out[k].data(),values[k]);
        return true;
    }

    // Two groups of four preserve the same nodes and reduction order as
    // the eight-wide path. Recompute the entire rule if either group fails.
    template<bool Gradient>
    __attribute__((target("avx2"),optimize("fp-contract=off")))
    bool packed_samples_avx2(const Nodes& nodes,const Motion& motion,Samples<Gradient>& out) const {
        using V=__m256d;
        const V largest=_mm256_set1_pd(std::numeric_limits<double>::max());
        const V smallest=_mm256_set1_pd(std::numeric_limits<double>::min());
        for(int i=0;i<8;i+=4) {
            const V cosine=_mm256_loadu_pd(nodes.cosine.data()+i);
            const V sine2=_mm256_loadu_pd(nodes.sine2.data()+i);
            const V r=lo_+width_*(1.+cosine),ir=1./r,u=r-pole_.re;
            const V d=u*u+pole_.im*pole_.im;
            if(_mm256_movemask_pd(_mm256_and_pd(_mm256_cmp_pd(d,smallest,_CMP_GE_OQ),
                                                _mm256_cmp_pd(d,largest,_CMP_LE_OQ)))!=15)return false;
            const V vr=u/d,vi=pole_.im/d;
            V surf;
            surface(ir,vr,vi,surf);
            if(_mm256_movemask_pd(_mm256_and_pd(_mm256_cmp_pd(surf,_mm256_setzero_pd(),_CMP_GT_OQ),
                                                _mm256_cmp_pd(surf,largest,_CMP_LE_OQ)))!=15)return false;
            V values[Gradient?6:1];
            moments<Gradient>(r,ir,vr,vi,cosine,sine2,_mm256_sqrt_pd(surf),motion,values);
            for(int k=0;k<(Gradient?6:1);++k)_mm256_storeu_pd(out[k].data()+i,values[k]);
        }
        return true;
    }
#endif
    template<bool Gradient>
    void samples(const Nodes& nodes,const Motion& motion,Samples<Gradient>& out) const {
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__)
        if constexpr(std::is_same_v<Real,double>) {
            if(__builtin_cpu_supports("avx512f")) {
                if(packed_samples<Gradient>(nodes,motion,out))return;
            } else if(__builtin_cpu_supports("avx2") && packed_samples_avx2<Gradient>(nodes,motion,out))return;
        }
#endif
        for(int i=0;i<8;++i) {
            const auto f=at<Gradient>(nodes.cosine[i],nodes.sine2[i],motion);
            for(int k=0;k<(Gradient?6:1);++k)out[k][i]=f[k];
        }
    }

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && !defined(LCBININT_ASTROMETRY_SCALAR)
    // Fit both endpoints and all interior samples for the three- and
    // six-panel rules into one pack. One further pack adds the six odd
    // nodes of the twelve-panel rule. Pad with valid duplicate samples
    // and exclude the extra lanes from every reduction.
    template<int Order>
    __attribute__((target("avx512f"),optimize("fp-contract=off")))
    bool packed_moments(const Motion& motion,double tol,PairMoments<Order>& result) const {
        using V=__m512d;
        constexpr double pi=3.14159265358979323846;
        static const auto nodes=[] {
            std::array<Nodes,2> table{};
            for(int b=0;b<2;++b)for(int j=0;j<8;++j) {
                const int i=b==0?2*std::min(j,6):2*std::min(j,5)+1;
                const double t=pi*i/12,sine=std::sin(t);
                table[b].cosine[j]=i==12?-1.:std::cos(t);
                table[b].sine2[j]=i==12?0.:sine*sine;
            }
            return table;
        }();
        V previous[Order+1]{},sum[Order+1]{};
        for(int b=0;b<2;++b) {
            Samples<true> f;
            if(!packed_samples<true>(nodes[b],motion,f))return false;
            V rows[6],columns[8];
            for(int j=0;j<6;++j)rows[j]=_mm512_loadu_pd(f[j].data());
            astrometry::packed::transpose<6>(rows,columns);
            const int n=b==0?6:12;
            bool done=true;
            for(int k=0;k<=Order;++k) {
                V v[7];
                for(int j=0;j<7;++j) {
                    const double r=lo_+width_*(1.+nodes[b].cosine[j]);
                    v[j]=k==0?columns[j]:columns[j]*(k==1?r:r*r);
                }
                if(!b) {
                    sum[k]=.5*(v[0]+v[6])+v[2]+v[4];
                    previous[k]=sum[k]*(pi/3);
                    sum[k]+=v[1]+v[3]+v[5];
                } else sum[k]+=((v[0]+v[1])+(v[2]+v[3]))+(v[4]+v[5]);
                const V h=sum[k]*(pi/n);
                const V err=2.*_mm512_abs_pd(h-previous[k])+32*std::numeric_limits<double>::epsilon()*_mm512_abs_pd(h);
                _mm512_mask_storeu_pd(&result.integral[6*k],63,h);
                _mm512_mask_storeu_pd(&result.error[6*k],63,err);
                if(_mm512_mask_cmp_pd_mask(63,err,tol*(_mm512_abs_pd(h)+rho_*rho_*.01),_CMP_NLE_UQ))done=false;
                previous[k]=h;
            }
            if(done)return true;
        }
        return false;
    }
#endif

public:
    RadialPairArithmetic(double lo,double hi,Complex e,double a,double m,double q,double rho,
               double X,double Y):
        lo_(lo),hi_(hi),width_((Real(hi)-lo_)*Real(.5)),m_(m),n_(1-m_),rho_(rho),dm_(Real(1)/((1+Real(q))*(1+Real(q)))),
        a_(a),m_lo_(m_/lo_),m_hi_(m_/hi_),m_both_(m_lo_/hi_),
        e_(Z(e)),pole_(a_*Z(e)),z_(Z(X,Y)*std::conj(Z(e))),X_(X),Y_(Y),q_(q) {
        const Z inv_lo=reciprocal(lo_-pole_.complex()),inv_hi=reciprocal(hi_-pole_.complex());
        inv_lo_=Components(inv_lo);
        if constexpr(Centered) {
            using Wide=std::complex<long double>;
            const Wide dir(e);
            const long double r=lo_,mass=m_,sep=a_;
            const Wide offset=(r-mass/r)-(1-mass)/(r-sep*dir)-Wide(X_,Y_)*std::conj(dir);
            // The two endpoints lie on the same source circle. Its chord
            // has slope D=g[lo,hi], so (g(lo)+width*D) is orthogonal
            // to D. Remove the component due to rounded boundary radii.
            const Z slope=1.+m_both_+n_*inv_lo*inv_hi;
            const Real norm=std::norm(slope);
            if(!std::isnormal(norm))throw std::runtime_error("degenerate radial chord");
            const Z anchor(offset);
            const Real shift=width_+(anchor*std::conj(slope)).real()/norm;
            at_lo_=Components(anchor-shift*slope);
        }
        end_offsets_=Components((lo_-m_lo_)+(hi_-m_hi_)-n_*(inv_lo+inv_hi)-Real(2)*z_.complex());
        lo_pole_=Components(n_*inv_lo);
        hi_pole_=Components(n_*inv_hi);
        both_poles_=Components(lo_pole_.complex()*inv_hi);
    }

    template<bool Gradient, int Order=0>
    RadialResult<Order> integrate(const Motion& motion,double tol) const {
        if constexpr(Gradient && std::is_same_v<Real,double> &&
                     std::numeric_limits<long double>::digits>std::numeric_limits<double>::digits) {
            const auto extended=[&] {
                const RadialPairArithmetic<long double> precise(lo_,hi_,e_.complex(),a_,m_,q_,rho_,X_,Y_);
                return precise.template integrate_rule<Gradient,Order>(motion,tol);
            };
            // Forming the small lens-source offset in a narrow image loses
            // absolute precision before division by rho. With a tighter
            // inner tolerance even adjacent radial samples can become noisy.
            const double roundoff=128*std::numeric_limits<double>::epsilon()*
                (1.+hi_+m_/lo_+std::abs(X_)+std::abs(Y_));
            if(tol*rho_<=roundoff)return extended();
            try {
                // Opposite sides of a small image can cancel to order rho^2.
                // Anchor once in extended precision only for intervals short
                // compared with the distances to both poles.
                if(tol*rho_*rho_<=roundoff && width_<=.01*lo_ &&
                   width_*width_<=1.e-4*std::norm(lo_-pole_.complex())) {
                    const RadialPairArithmetic<double,true> centered(lo_,hi_,e_.complex(),a_,m_,q_,rho_,X_,Y_);
                    return centered.template integrate_rule<Gradient,Order>(motion,tol);
                }
                return integrate_rule<Gradient,Order>(motion,tol);
            } catch(const std::runtime_error&) {
                return extended();
            }
        } else return integrate_rule<Gradient,Order>(motion,tol);
    }

    template<bool Gradient, int Order=0>
    RadialResult<Order> integrate_rule(const Motion& motion,double tol) const {
        constexpr int fields=Gradient?6:1;
        constexpr int axes=(Order+1)*fields;
        // The radial nodes already carry the area element and its shape
        // derivative. Multiplication by r gives the first moment on the ray.
        // At a moving angle the rotation is applied by the outer rule.
        using Packet=RadialResult<Order>;
        using Sum=decltype(Packet::integral);
        const auto component=[&](const Samples<Gradient>& values,const Nodes& nodes,int k,int j) {
            if constexpr(Order==2)if(k>=2*fields) {
                const double r=double(lo_+width_*(1.+nodes.cosine[j]));
                return r*r*values[k-2*fields][j];
            }
            if constexpr(Order>=1)if(k>=fields)
                return double(lo_+width_*(1.+nodes.cosine[j]))*values[k-fields][j];
            return values[k][j];
        };
        constexpr double pi=3.14159265358979323846;
        // The first pack includes the upper endpoint and every interior
        // sample for the order-eight rule. Subsequent packs only add nodes.
        static const auto nodes=[] {
            std::array<Nodes,4> table{};
            for(int b=0;b<4;++b)for(int j=0;j<8;++j) {
                const int n=b==0?8:b==1?16:32;
                const int i=b==0?j:(b==3?17:1)+2*j;
                const double t=pi*i/n,sine=std::sin(t);
                table[b].cosine[j]=std::cos(t);
                table[b].sine2[j]=sine*sine;
            }
            return table;
        }();
        Packet result;
        Sum sum{},previous{};
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && !defined(LCBININT_ASTROMETRY_SCALAR)
        if constexpr(Gradient && Order>0 && std::is_same_v<Real,double>) {
            // Exceptional pole distances and unresolved intervals retain
            // the scalar checks and adaptive radial fallback below.
            if(__builtin_cpu_supports("avx512f") &&
               packed_moments<Order>(motion,tol,result))return result;
        }
#endif
        const auto left=at<Gradient>(-1.,0.,motion);
        for(int b=0;b<4;++b) {
            Samples<Gradient> out;
            samples<Gradient>(nodes[b],motion,out);
            const int n=b==0?8:b==1?16:32;
            bool done=true;
            for(int k=0;k<axes;++k) {
                Lanes f;
                for(int j=0;j<8;++j)f[j]=component(out,nodes[b],k,j);
                if(b==0) {
                    double endpoint=left[k%fields];
                    if(k>=fields)endpoint*=double(lo_);
                    if(k>=2*fields)endpoint*=double(lo_);
                    sum[k]=.5*(endpoint+f[0])+f[4]+(f[2]+f[6]);
                    previous[k]=sum[k]*(pi/4);
                    sum[k]+=(f[1]+f[3])+(f[5]+f[7]);
                } else {
                    sum[k]+=((f[0]+f[1])+(f[2]+f[3]))+((f[4]+f[5])+(f[6]+f[7]));
                }
                if(b==2)continue;
                const double h=sum[k]*(pi/n);
                result.integral[k]=h;
                result.error[k]=2.*std::abs(h-previous[k])+32*std::numeric_limits<double>::epsilon()*std::abs(h);
                if(!(result.error[k]<=tol*(std::abs(h)+rho_*rho_*.01)))done=false;
                previous[k]=h;
            }
            if(b!=2 && done)return result;
        }
        // A nearby interior fold can concentrate the angular derivative in a
        // short part of this radial interval. Refine only those radial panels.
        constexpr int max_depth=24;
        using K=boost::math::quadrature::gauss_kronrod<double,15>;
        using G=boost::math::quadrature::gauss<double,7>;
        struct Shift { Lanes cosine,sine; };
        static const auto shifts=[] {
            std::array<Shift,max_depth+1> table{};
            for(int d=0;d<=max_depth;++d)for(int j=0;j<8;++j) {
                const double delta=std::ldexp(pi,-1-d)*K::abscissa()[j];
                table[d].cosine[j]=std::cos(delta);
                table[d].sine[j]=std::sin(delta);
            }
            return table;
        }();
        const auto coarse=result.integral;
        result={};
        const auto refine=[&](auto&& self,double begin,double end,int depth)->void {
            const double mid=.5*(begin+end),half=.5*(end-begin);
            const double cm=std::cos(mid),sm=std::sin(mid);
            Nodes plus,minus;
            for(int j=0;j<8;++j) {
                // sin/cos(mid + delta) and sin/cos(mid - delta). The
                // displacements are shared by every panel at this depth.
                const double c=shifts[depth].cosine[j],s=shifts[depth].sine[j];
                plus.cosine[j]=std::clamp(cm*c-sm*s,-1.,1.);
                minus.cosine[j]=std::clamp(cm*c+sm*s,-1.,1.);
                const double sp=sm*c+cm*s,sn=sm*c-cm*s;
                plus.sine2[j]=sp*sp;
                minus.sine2[j]=sn*sn;
            }
            Samples<Gradient> upper,lower;
            samples<Gradient>(plus,motion,upper);
            samples<Gradient>(minus,motion,lower);
            Sum high{},low{},abs_sum{},error{};
            for(int axis=0;axis<axes;++axis) {
                for(int j=0;j<8;++j) {
                    const double pair=j==0?component(upper,plus,axis,0):component(upper,plus,axis,j)+component(lower,minus,axis,j);
                    const double magnitude=j==0?std::abs(component(upper,plus,axis,0)):std::abs(component(upper,plus,axis,j))+std::abs(component(lower,minus,axis,j));
                    high[axis]+=K::weights()[j]*pair;
                    abs_sum[axis]+=K::weights()[j]*magnitude;
                    if(j%2==0)low[axis]+=G::weights()[j/2]*pair;
                }
            }
            bool split=false;
            for(int k=0;k<axes;++k) {
                high[k]*=half;
                error[k]=2*std::abs(high[k]-half*low[k])+
                    32*std::numeric_limits<double>::epsilon()*half*abs_sum[k];
                const double scale=(end-begin)/pi*(std::abs(coarse[k])+rho_*rho_*.01)+std::abs(high[k]);
                if(!(error[k]<=tol*scale))split=true;
            }
            if(split) {
                if(depth==max_depth)throw std::runtime_error("weighted radial quadrature exhausted");
                self(self,begin,mid,depth+1);self(self,mid,end,depth+1);
            } else for(int k=0;k<axes;++k) {
                result.integral[k]+=high[k];
                result.error[k]+=error[k];
            }
        };
        refine(refine,0.,pi,0);
        return result;
    }
};
using RadialPair=RadialPairArithmetic<double>;

// For an isolated image both the radial width and peak sqrt-limb brightness
// vanish like sin(t) at the angular endpoints. Interpolate after dividing by
// sin^2(t), then integrate the Chebyshev polynomials U_k against 1-x^2.
// This uses the same nested nodes as the uniform-area rule.
template<int Limit,bool Gradient,int Axes=(Gradient?6:1),int First=2>
struct IsolatedRule {
    // Each refinement fills the odd nodes before summing. The even nodes
    // are exactly those written at the preceding order. The first grid
    // must supply every interior node, including even ones.
    static_assert(First>=2 && Limit%First==0 && ((Limit/First)&(Limit/First-1))==0);
    static constexpr int axes=Axes;
    struct Node { std::array<double,axes> integral,error; };
    std::array<Node,Limit> nodes;

    void set(int i,const RadialPair& pair,double tolerance) {
        const auto v=pair.integrate<false>({},tolerance);
        static_assert(!Gradient && Axes==1);
        nodes[i]={{v.integral[0]},{v.error[0]}};
    }
    Node sum(int n) const {
        constexpr double pi=3.14159265358979323846;
        static const auto weights=[] {
            std::array<std::array<double,Limit>,Limit+1> table{};
            for(int order=First;order<=Limit;order*=2)for(int j=1;j<order;++j) {
                const double t=pi*j/order;
                double w=0.;
                for(int k=1;k<order;k+=2)
                    w+=4.*std::sin(k*t)/(k*(4-k*k));
                table[order][j]=2*w/(pi*std::sin(t));
            }
            return table;
        }();
        Node result{};
        for(int j=1;j<n;++j) {
            const auto i=j*(Limit/n);
            const double w=weights[n][j];
            for(int k=0;k<axes;++k) {
                result.integral[k]+=w*nodes[i].integral[k];
                result.error[k]+=std::abs(w)*nodes[i].error[k];
            }
        }
        return result;
    }
};
} // namespace lcbinint::ray_experiment::linear_limb
