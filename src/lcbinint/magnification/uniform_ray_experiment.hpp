#pragma once
#include "algebraic_boundary/angular_projection_events.hpp"
#include "algebraic_boundary/angular_projection_filter.hpp"
#include "algebraic_boundary/exact_angular_projection.hpp"
#include "angular_linear_limb.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <boost/math/quadrature/gauss_kronrod.hpp>
#include <boost/math/quadrature/gauss.hpp>
#include <boost/multiprecision/cpp_bin_float.hpp>
#include <complex>
#include <iterator>
#include <map>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <string>
#include <utility>
#include <vector>
#include <gsl/gsl_poly.h>

namespace lcbinint::ray_experiment {
using C = std::complex<double>;
using Motion = std::array<double,5>;
using Vec = std::array<double,6>; // Flux and derivatives in x, y, rho, q, s.
constexpr double pi = 3.14159265358979323846;
inline double dot(C p,C q) {return std::real(std::conj(p)*q);}

// A nested extension of G7/K15, distinct from the usual G15/K31.
// The 16 new abscissae are the roots of the monic even polynomial E16
// for which P15*E16 is orthogonal to degrees 0..15 on [-1,1]. P15 is
// the node polynomial of K15. Matching the even moments through degree
// 30 then gives these positive weights and exactness through degree 47.
// Even indices reuse the original K15 nodes. See test_core for moments.
struct ExtendedAngularRule {
    static constexpr double nodes[]{
        0.0, 0.10452827381078071, 0.20778495500789848, 0.3085792479105878,
        0.4058451513773972, 0.498636786552832, 0.5860872354676911, 0.6673480981043002,
        0.7415311855993945, 0.8076889391724376, 0.8648644233597691, 0.9122048827832628,
        0.9491079123427585, 0.9753835882088934, 0.9914553711208126, 0.9986871096784667};
    static constexpr double weights[]{
        0.10474321356480584, 0.10409995547269736, 0.10221418000570275, 0.09919685766743291,
        0.09517802993183068, 0.0902618021465586, 0.08449876530124302, 0.07787534711524599,
        0.07033204641040065, 0.061821985645449856, 0.05238437082098269, 0.042193500584546594,
        0.03157770621704586, 0.021039446258726797, 0.011319468444683435, 0.003634931195049884};
    // Largest inherited weight ratio is below 0.501. A single upper
    // bound propagates the nonnegative error sums without storing each one.
    static constexpr double inherited_bound=.501;
};

struct Solver {
    double a,q,rho,m,X,Y;
    double value_atol=0.,value_rtol=0.;
    bool measure_scalar_roots=false;
    bool retry_gradient=false;
    double gradient_score=0.;
    int ray_calls=0;
    double limb_c=0.;
    Vec limb_node_error{};
    bool support_complete=false;
    Vec integration_error{INFINITY,INFINITY,INFINITY,INFINITY,INFINITY,INFINITY};
    double radial_area_error=0.;
    Motion tangent_absolute{};
    // Largest accepted physical residual divided by its radial slope in
    // roots(). The uncertainty in (hi²-lo²)/2 scales with both radii.
    static constexpr double root_relative_uncertainty=1e-12;
    struct Anchor {
        double angle=0;
        int count=0;
        std::array<double,6> radii{},slope{};
        bool have_slope=false;
    };
    // A quadrature panel is traversed in angular order. Keep its midpoint
    // and a bounded history when descending into a child panel.
    std::array<Anchor,24> anchors;
    int anchor_count=0,next_anchor=1;
    static Anchor cold_anchor(double angle,const std::vector<double>& radii) {
        Anchor out;out.angle=angle;out.count=int(radii.size());
        std::copy(radii.begin(),radii.end(),out.radii.begin());
        return out;
    }
    std::map<double,Motion> contact_motion;
    std::map<double,double> contact_radii;
    std::array<C,5> center_images{};
    size_t num_center_images=0;
    Solver(const Solver&)=delete;
    Solver& operator=(const Solver&)=delete;
    gsl_poly_complex_workspace* work = nullptr;
    gsl_poly_complex_workspace* stationary_work = nullptr;
    Solver(double separation,double ratio,double radius,double x,double y):
        a(separation),q(ratio),rho(radius),m(q/(1+q)),X(x+(1-m)*a),Y(y) {}
    ~Solver() {
        if (work) gsl_poly_complex_workspace_free(work);
        if (stationary_work) gsl_poly_complex_workspace_free(stationary_work);
    }
    C mapped(double r,C e) const {return r*e-m*e/r-(1-m)*e/(r-a*e)-C(X,Y);}
    C fr(double r,C e) const {C h=r-a*e;return e+m*e/(r*r)+(1-m)*e/(h*h);}
    struct RayPoint {
        C offset, radial, e_over_h, e_over_h2;
    };
    RayPoint ray_point(double r,C e) const {
        const C h=r-a*e;
        const double d=std::norm(h);
        C inv_h;
        if(std::isnormal(d) && std::isfinite(1./d)) {
            const double reciprocal=1./d;
            inv_h={h.real()*reciprocal,-h.imag()*reciprocal};
        } else inv_h=1./h;
        const C j=e*inv_h,k=j*inv_h;
        const double inv_r=1./r,n=1-m;
        return {r*e-(m*inv_r)*e-n*j-C(X,Y),(1+m*inv_r*inv_r)*e+n*k,j,k};
    }
    double root_area_uncertainty(double r,const RayPoint& p,double radius_over_slope) const {
        const double eps=std::numeric_limits<double>::epsilon();
        const double map_noise=16*eps*(1+r+m/r+std::abs(X)+std::abs(Y)+
            (1-m)*(std::abs(p.e_over_h.real())+std::abs(p.e_over_h.imag())));
        const double residual=std::abs(std::norm(p.offset)-rho*rho)+map_noise*(2*rho+map_noise);
        return 2*radius_over_slope*residual+8*eps*r*(1+r);
    }
    double scalar_pair_uncertainty(double lo,double hi,C e) const {
        if(!measure_scalar_roots)
            return root_relative_uncertainty*(lo*(1+lo)+hi*(1+hi));
        const auto uncertainty=[&](double r) {
            const auto p=ray_point(r,e);
            return root_area_uncertainty(r,p,r/std::abs(dot(p.offset,p.radial)));
        };
        return uncertainty(lo)+uncertainty(hi);
    }
    // Descartes on the projective interval r=t/(1-t), 0<t<1.
    // The Bernstein coefficients of (1-t)^6 P(t/(1-t)) are P_k/C(6,k).
    // With zero or one sign variations the number is exact. Subdivide
    // for larger variations; uncertain signs leave the count unresolved.
    using Brackets=std::vector<std::pair<long double,long double>>;
    using WideRay=boost::multiprecision::cpp_bin_float_oct;
    template<class W> using Bernstein = std::array<W,7>;
    template<class W,size_t N>
    static int bernstein_count(std::array<W,N> b,std::array<W,N> scale,int depth,int& budget,
                               Brackets* brackets,long double lo,long double hi) {
        constexpr int degree=int(N)-1;
        if(--budget<0)return -1;
        int changes=0,sign=0;
        const W guard=2048*(std::is_same_v<W,__float128>?
            W(0x1p-112L):W(std::numeric_limits<W>::epsilon()));
        const W floor=std::is_same_v<W,double>?W(0x1p-1022):W(std::numeric_limits<long double>::min());
        for(int i=0;i<=degree;++i) {
            if(!((b[i]<0?-b[i]:b[i])>guard*scale[i]+floor))return -1;
            const int next=b[i]>0?1:-1;
            changes+=sign && next!=sign;
            sign=next;
        }
        if(changes<=1) {
            if(changes && brackets)brackets->push_back({lo,hi});
            return changes;
        }
        if(depth>=(std::is_same_v<W,WideRay>?96:48))return -1;
        std::array<W,N> left,right,left_scale,right_scale;
        left[0]=b[0];right[degree]=b[degree];left_scale[0]=scale[0];right_scale[degree]=scale[degree];
        for(int k=1;k<=degree;++k) {
            for(int j=0;j<=degree-k;++j) {
                b[j]=(b[j]+b[j+1])*W(.5);
                scale[j]=(scale[j]+scale[j+1])*W(.5);
            }
            left[k]=b[0];right[degree-k]=b[degree-k];
            left_scale[k]=scale[0];right_scale[degree-k]=scale[degree-k];
        }
        const auto mid=.5L*(lo+hi);
        const int lc=bernstein_count(left,left_scale,depth+1,budget,brackets,lo,mid);
        if(lc<0)return -1;
        const int rc=bernstein_count(right,right_scale,depth+1,budget,brackets,mid,hi);
        return rc<0?-1:lc+rc;
    }
#if defined(__SIZEOF_INT128__)
    // A count needs signs only. Dyadic de Casteljau subdivision can do
    // the averages in fixed point even for a polynomial built in binary128.
    // Keep the last entry of each row in place for the right child.
    template<class Integer>
    static int dyadic_count(Bernstein<Integer> b,Integer guard,int depth,int& budget) {
        if(--budget<0)return -1;
        int changes=0;
        for(int i=0;i<7;++i) {
            if(!(b[i]>guard || b[i]<-guard))return -1;
            if(i>0)changes+=((b[i]<0)!=(b[i-1]<0));
        }
        if(changes<2)return changes;
        if(depth>=48)return -1;
        Bernstein<Integer> left;
        left[0]=b[0];
        for(int k=1;k<=6;++k) {
            for(int j=0;j<=6-k;++j)b[j]=(b[j]+b[j+1])>>1;
            left[k]=b[0];
        }
        const int l=dyadic_count(left,guard,depth+1,budget);
        if(l<0)return -1;
        const int r=dyadic_count(b,guard,depth+1,budget);
        return r<0?-1:l+r;
    }

    template<class T>
    static int fixed_count(const Bernstein<T>& b,const Bernstein<T>& scale) {
        using Integer=std::conditional_t<std::is_same_v<T,double>,long long,__int128>;
        constexpr int bits=std::is_same_v<T,double>?60:121;
        constexpr int precision=std::is_same_v<T,__float128>?112:std::numeric_limits<T>::digits-1;
        static_assert(bits >= precision && bits + 2 < int(sizeof(Integer)*8));
        const T largest=*std::max_element(scale.begin(),scale.end());
        // Bound the exponent before conversion to double. The original
        // per-coefficient check handles extreme ranges and close signs.
        if(!(largest>=T(1.e-100) && largest<=T(1.e100)))return -1;
        int exponent;
        std::frexp(double(largest),&exponent);
        const T factor=T(std::ldexp(1.,bits-exponent));
        constexpr Integer limit=Integer(1)<<(bits+1);
        Bernstein<Integer> scaled;
        for(int i=0;i<7;++i) {
            const T x=b[i]*factor;
            if(!(x<T(limit) && x>-T(limit)))return -1;
            scaled[i]=Integer(x);
        }
        // The scaled maximum majorant is below 2^(bits+1), including
        // exponent rounding. Positive averaging cannot increase it. Use
        // the same 2048 eps guard as bernstein_count, plus 512 integer
        // units for conversion and at most 6*48 rounded midpoint steps.
        // The limit above also leaves headroom for every signed sum.
        constexpr Integer guard=(Integer(1)<<(bits-precision+12))+512;
        int budget=120;
        return dyadic_count(scaled,guard,0,budget);
    }
#endif
    template<class T>
    int isolate_positive(double theta,Brackets* brackets=nullptr) const {
        // Absolute-expression majorants cover cancellation when building P.
        // Positive averaging propagates them through the de Casteljau tree.
        using W=std::complex<T>;
        const W e(T(std::cos(theta)),T(std::sin(theta))),z(X,Y);
        const T s=a,h=rho,M=m;
        const W ee=e*e;
        const std::array<W,4> n{{M*s*ee,(s*z-W(1,0))*e,-(s*ee+z),e}};
        const T zn=T(std::abs(X))+T(std::abs(Y));
        const std::array<T,4> size{{4*M*s,2*(s*zn+1),4*s+zn,2}};
        Bernstein<T> b{},scale{};
        for(int i=0;i<4;++i)for(int j=i;j<4;++j) {
            const int multiplicity=i==j?1:2;
            b[i+j]+=multiplicity*(n[i].real()*n[j].real()+n[i].imag()*n[j].imag());
            scale[i+j]+=multiplicity*size[i]*size[j];
        }
        // Use the same rounded direction in numerator and denominator.
        b[2]-=h*h*s*s*std::norm(e);b[3]+=2*h*h*s*e.real();b[4]-=h*h;
        scale[2]+=4*h*h*s*s;scale[3]+=2*h*h*s;scale[4]+=h*h;
        constexpr int choose[]{1,6,15,20,15,6,1};
        for(int i=0;i<7;++i){b[i]/=choose[i];scale[i]/=choose[i];}
        int budget=std::is_same_v<T,WideRay>?480:120;
        if(brackets)brackets->clear();
#if defined(__SIZEOF_INT128__)
        if constexpr(std::is_same_v<T,double> || std::is_same_v<T,long double> ||
                     std::is_same_v<T,__float128>) {
            if(!brackets) {
                const int result=fixed_count(b,scale);
                if(result>=0)return result;
            }
        }
#endif
        return bernstein_count(b,scale,0,budget,brackets,0,1);
    }
    int positive_root_count(double theta) {
        int count=isolate_positive<double>(theta);
        if(count<0)count=isolate_positive<long double>(theta);
        if(count<0)count=isolate_positive<__float128>(theta);
        // A planetary image near a lens pole can lose even the binary128
        // sign when its two radial crossings nearly coincide. Repeat only
        // uncertain Descartes tests with a 237-bit significand.
        if(count<0)count=isolate_positive<WideRay>(theta);
        if(count<0 || (count&1))throw std::runtime_error("unresolved half-ray crossing count");
        return count;
    }
    // At a physical fold two positive roots coincide. Deflate that pair and
    // count the remaining four roots to distinguish, e.g., 4 -> 2 from 2 -> 0.
    int crossings_at_fold(double theta,double radius) const {
        using L=long double; using Z=std::complex<L>;
        const L r=radius,s=a,h=rho,M=m;
        const Z e=std::polar(1.L,L(theta)),z(X,Y);
        const std::array<Z,4> n{{M*s*e*e,(s*z-1.L)*e*r,-(s*e*e+z)*r*r,e*r*r*r}};
        const std::array<Z,3> d{{{},-h*s*e*r,h*r*r}};
        std::array<L,7> p{},scale{};
        const auto accumulate=[&](const auto& terms,L sign) {
            for(size_t i=0;i<terms.size();++i)for(size_t j=i;j<terms.size();++j) {
                const L mult=i==j?1:2;
                p[i+j]+=sign*mult*std::real(std::conj(terms[i])*terms[j]);
                scale[i+j]+=mult*(std::abs(terms[i].real())+std::abs(terms[i].imag()))*
                                 (std::abs(terms[j].real())+std::abs(terms[j].imag()));
            }
        };
        accumulate(n,1); accumulate(d,-1);
        // In u=r'/radius the factor is (u-1)^2. Divide from both ends
        // so that small low-order terms survive cancellation at large u.
        std::array<L,5> b{{p[0],p[1]+2*p[0],0,p[5]+2*p[6],p[6]}};
        std::array<L,5> bs{{scale[0],scale[1]+2*scale[0],0,scale[5]+2*scale[6],scale[6]}};
        b[2]=p[2]+2*b[1]-b[0]; bs[2]=scale[2]+2*bs[1]+bs[0];
        const L other=scale[4]+2*bs[3]+bs[4];
        if(other<bs[2]) {b[2]=p[4]+2*b[3]-b[4];bs[2]=other;}
        constexpr int choose[]{1,4,6,4,1};
        for(int j=0;j<=4;++j){b[j]/=choose[j];bs[j]/=choose[j];}
        int budget=70;
        return bernstein_count(b,bs,0,budget,nullptr,0,1);
    }
    std::vector<double> recover_roots(double theta,int expected) const {
        Brackets intervals;
        int n=isolate_positive<long double>(theta,&intervals);
        if(n<0)n=isolate_positive<__float128>(theta,&intervals);
        if(n<0)n=isolate_positive<WideRay>(theta,&intervals);
        if(n<0 || (n&1) || (expected>=0 && n!=expected))
            throw std::runtime_error("unresolved positive ray roots");
        std::vector<double> result;
        result.reserve(n);
        const std::complex<long double> e(std::cos(theta),std::sin(theta)),z(X,Y);
        const long double mass=m,sep=a,source_radius=rho;
        // Evaluate the physical sign in factored form. This avoids cancellation
        // in the expanded sextic when the two boundaries straddle a tiny image.
        auto inside=[&](long double t) {
            if(t==0 || t==1)return false;
            const long double r=t/(1-t);
            const auto h=r-sep*e;
            const auto numerator=(e*(r*r-mass)-z*r)*h-(1-mass)*e*r;
            return std::norm(numerator)<source_radius*source_radius*r*r*std::norm(h);
        };
        for(auto interval:intervals) {
            auto lo=interval.first,hi=interval.second;
            const bool initial=inside(lo);
            if(initial==inside(hi))throw std::runtime_error("unbracketed positive ray crossing");
            for(int j=0;j<100;++j) {
                const auto mid=.5L*(lo+hi);
                if(mid==lo || mid==hi)break;
                if(inside(mid)==initial)lo=mid;else hi=mid;
            }
            const auto t=.5L*(lo+hi);
            const double r=double(t/(1-t));
            if(!std::isfinite(r) || !(r>0) || (!result.empty() && !(result.back()<r)))
                throw std::runtime_error("unresolved half-ray interval width");
            result.push_back(r);
        }
        return result;
    }
    // For fixed theta, the lens numerator is cubic and its denominator quadratic.
    // Solve |N|^2 - rho^2 |D|^2 = 0, retaining the positive radii.
    std::vector<double> roots(double theta,int expected=-1) {
        const C e=std::polar(1.,theta),Z(X,Y);
        std::array<C,4>N{{m*a*e*e,Z*a*e-e,-(a*e*e+Z),e}};
        std::array<C,3>D{{0.,-a*e,1.}};
        double c[7]{},root[12];
        for (int k=0;k<4;++k)for (int j=0;j<4;++j)c[j+k]+=dot(N[k],N[j]);
        for (int k=0;k<3;++k)for (int j=0;j<3;++j)c[j+k]-=rho*rho*dot(D[k],D[j]);
        if (!work) work=gsl_poly_complex_workspace_alloc(7);
        if (!work || !std::all_of(c,c+7,[](double v) {return std::isfinite(v);}) || !(c[6]>0))
            throw std::runtime_error("nonfinite ray polynomial");
        if (gsl_poly_complex_solve(c,7,work,root)) return recover_roots(theta,expected);
        std::vector<double> rr;
        rr.reserve(6);
        for (int i=0;i<6;++i)if (root[2*i]>0 && std::abs(root[2*i+1])<1e-10) {
            double r=root[2*i];
            for (int j=0;j<4;++j) {
                const auto p=ray_point(r,e);
                double step=(std::norm(p.offset)-rho*rho)/(2*dot(p.offset,p.radial));
                if (!std::isfinite(step) || std::abs(step)>1e-4*(1+r)) break;
                r-=step;if (std::abs(step)<1e-15*(1+r)) break;
            }
            if (!(r>0) || !std::isfinite(r)) return recover_roots(theta,expected);
            rr.push_back(r);
        }
        std::sort(rr.begin(),rr.end());
        if (rr.size()%2 || (expected>=0 && int(rr.size())!=expected))return recover_roots(theta,expected);
        for(std::size_t j=0;j<rr.size();++j) {
            const auto p=ray_point(rr[j],e);
            const double slope=dot(p.offset,p.radial);
            // Outside intervals alternate with inside intervals. Check the
            // physical root, not just the small imaginary part of a GSL seed.
            if(!(slope*(j%2?1.:-1.)>0) || !(std::abs(std::norm(p.offset)-rho*rho)
                <=1e-12*(1+rr[j])*std::abs(slope)) || (j && rr[j-1]>=rr[j]))
                return recover_roots(theta,expected);
        }
        return rr;
    }
    // Rotate one half-ray onto the real axis. The lens and source projections
    // are constant through every radial Newton step and for every image pair.
    struct RadialPoint {
        double gx,gy,slope,ir,vr,vi,radial_real,radial_imag;
    };
    struct ScalarRay {
        double lx,ly,sx,sy,m,n,h2;
        RadialPoint at(double r) const {
            const double u=r-lx,inv=1/(u*u+ly*ly),ir=1/r;
            const double vr=u*inv,vi=ly*inv;
            const double real=n*(vr*vr-vi*vi),imag=2*n*vr*vi;
            const double gx=(r-m*ir)-sx-n*vr,gy=-sy-n*vi;
            const double der=gx*(1+m*ir*ir+real)+gy*imag;
            return {gx,gy,der,ir,vr,vi,real,imag};
        }
        bool polish(double& r,int sign,double* slope=nullptr,RadialPoint* point=nullptr,int step=0) const {
            for(;step<12 && r>0;++step) {
                const double old=r;
                const auto p=at(r);
                const double der=p.slope, gx=p.gx,gy=p.gy,j2r=p.radial_real,j2i=p.radial_imag;
                const double dr=(gx*gx+gy*gy-h2)/(2*der);
                if(!std::isfinite(dr) || std::abs(dr)>.4*r)return false;
                r-=dr;
                if(std::abs(dr)<4e-14*(1+r) && sign*der>0) {
                    if(point)*point=r==old?p:at(r);
                    if(slope) {
                        const double tx=sx-lx*j2r+ly*j2i;
                        const double ty=sy-lx*j2i-ly*j2r;
                        *slope=(gx*ty-gy*tx)/der;
                    }
                    return true;
                }
                // A fixed point with the wrong crossing orientation cannot
                // change under further iterations on this same ray.
                if(r==old)return false;
            }
            return false;
        }
        // The two crossings are independent. Advance both Newton iterations
        // together until one converges, then finish the other with the
        // remaining iteration budget.
        bool polish_pair(double& left,double& right,RadialPoint* points) const {
            for(int k=0;k<12 && left>0 && right>0;++k) {
                const auto low=at(left),high=at(right);
                const double dl=(low.gx*low.gx+low.gy*low.gy-h2)/(2*low.slope);
                const double dh=(high.gx*high.gx+high.gy*high.gy-h2)/(2*high.slope);
                if(!(std::abs(dl)<=.4*left && std::abs(dh)<=.4*right))return false;
                const double l=left-dl,r=right-dh;
                const bool cl=std::abs(dl)<4e-14*(1+l) && low.slope<0;
                const bool cr=std::abs(dh)<4e-14*(1+r) && high.slope>0;
                if((l==left && !cl) || (r==right && !cr))return false;
                if(cl && points)points[0]=l==left ? low:at(l);
                if(cr && points)points[1]=r==right ? high:at(r);
                left=l;right=r;
                if(cl || cr)
                    return (cl || polish(left,-1,nullptr,points,k+1)) &&
                           (cr || polish(right,1,nullptr,points ? points+1 : nullptr,k+1));
            }
            return false;
        }
    };
    ScalarRay scalar_ray(C e) const {
        return {a*e.real(),a*e.imag(),X*e.real()+Y*e.imag(),Y*e.real()-X*e.imag(),m,1-m,rho*rho};
    }
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
    __attribute__((target("avx512f")))
    static __m512d duplicate_four(double a,double b,double c,double d) {
        return _mm512_setr_pd(a,a,b,b,c,c,d,d);
    }
    // Four independent directions, with a falling and a rising crossing
    // in adjacent lanes. Commit only complete batches. Scalar retries
    // therefore start from the same predictors as the generic path.
    __attribute__((target("avx512f,avx512dq"),optimize("fp-contract=off")))
    static bool polish_four(const ScalarRay* rays,double* radii) {
        using V=__m512d;
        const V lx=duplicate_four(rays[0].lx,rays[1].lx,rays[2].lx,rays[3].lx);
        const V ly=duplicate_four(rays[0].ly,rays[1].ly,rays[2].ly,rays[3].ly);
        const V sx=duplicate_four(rays[0].sx,rays[1].sx,rays[2].sx,rays[3].sx);
        const V sy=duplicate_four(rays[0].sy,rays[1].sy,rays[2].sy,rays[3].sy);
        const V m=_mm512_set1_pd(rays[0].m), n=_mm512_set1_pd(rays[0].n);
        const V h2=_mm512_set1_pd(rays[0].h2);
        V r=_mm512_loadu_pd(radii);
        if(_mm512_cmp_pd_mask(r,V{},_CMP_GT_OQ)!=0xff)return false;
        __mmask8 active=0xff;
        for(int k=0;k<12;++k) {
            const V u=r-lx,inv=1./(u*u+ly*ly),ir=1./r;
            const V vr=u*inv,vi=ly*inv;
            const V real=n*(vr*vr-vi*vi),imag=2.*n*vr*vi;
            const V gx=(r-m*ir)-sx-n*vr,gy=-sy-n*vi;
            const V der=gx*(1.+m*ir*ir+real)+gy*imag;
            const V dr=(gx*gx+gy*gy-h2)/(2.*der);
            const V step=_mm512_abs_pd(dr);
            if(active & ~_mm512_cmp_pd_mask(step,.4*r,_CMP_LE_OQ))return false;
            const V next=_mm512_mask_sub_pd(r,active,r,dr);
            const __mmask8 oriented=(0x55 & _mm512_cmp_pd_mask(der,V{},_CMP_LT_OQ)) |
                                    (0xaa & _mm512_cmp_pd_mask(der,V{},_CMP_GT_OQ));
            active &= ~(oriented & _mm512_cmp_pd_mask(step,4e-14*(1.+next),_CMP_LT_OQ));
            if(!active) {
                if((_mm512_cmp_pd_mask(next,_mm512_permute_pd(next,0x55),_CMP_LT_OQ)&0x55)!=0x55)
                    return false;
                _mm512_storeu_pd(radii,next);
                return true;
            }
            if(active & _mm512_cmp_pd_mask(next,r,_CMP_EQ_OQ))return false;
            r=next;
        }
        return false;
    }
#endif
    template<bool WithGradient=true>
    Anchor& intersections(double t,C e,std::array<RadialPoint,6>& points) {
        ++ray_calls;
        int near=0;
        double best=std::abs(anchors[0].angle-t);
        for(int i=1;i<anchor_count;++i) {
            const double distance=std::abs(anchors[i].angle-t);
            if(distance<best){best=distance;near=i;}
        }
        const auto scalar=scalar_ray(e);
        const auto& anchor=anchors[near];
        if(t==anchor.angle) {
            if constexpr(WithGradient)
                for(int i=0;i<anchor.count;++i)points[i]=scalar.at(anchor.radii[i]);
            return anchors[near];
        }
        Anchor result;
        result.angle=t;result.count=anchor.count;
        bool ok=true;
        for (int i=0;i<result.count;++i) {
                const double old=anchor.radii[i];
                double r=old;
                if(anchor.have_slope) {
                    const double change=(t-anchor.angle)*anchor.slope[i];
                    if(std::abs(change)<.25*old &&
                       (!i || old+change>.5*(old+anchor.radii[i-1])) &&
                       (i+1==result.count || old+change<.5*(old+anchor.radii[i+1])))
                        r+=change;
                }
                result.radii[i]=r;
        }
        bool packed=false;
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
        // Four or six crossings on a single ray are independent once
        // the slope predictions have been made. Duplicate the first pair
        // into unused lanes and commit only an ordered, complete batch.
        if(result.count>=4 && projection::fast_vector_filter_available()) {
            const ScalarRay rays[]{scalar,scalar,scalar,scalar};
            double radii[8];
            for(int i=0;i<8;++i)radii[i]=result.radii[i<result.count ? i : i%2];
            packed=polish_four(rays,radii);
            for(int i=2;i<result.count && packed;i+=2)packed=radii[i-1]<radii[i];
            if(packed)for(int i=0;i<result.count;++i) {
                result.radii[i]=radii[i];
                points[i]=scalar.at(radii[i]);
            }
        }
#endif
        for(int i=0;i<result.count && !packed;i+=2) {
            auto& lo=result.radii[i];auto& hi=result.radii[i+1];
            ok=scalar.polish_pair(lo,hi,&points[i]);
            // Near a fold the roots move together and their individual slope
            // predictors can overshoot. Project the last interval's center
            // onto this ray and retry both physical endpoints.
            if(!ok && projected_pair(e,.5*(anchor.radii[i]+anchor.radii[i+1]),lo,hi))
                ok=scalar.polish_pair(lo,hi,&points[i]);
            if(!ok || !(lo<hi) || (i && !(result.radii[i-1]<lo))){ok=false;break;}
        }
        if constexpr(!WithGradient)if(ok) {
            for(int j=0;j<result.count;++j) {
                const auto& p=points[j];
                const double tx=scalar.sx-scalar.lx*p.radial_real+scalar.ly*p.radial_imag;
                const double ty=scalar.sy-scalar.lx*p.radial_imag-scalar.ly*p.radial_real;
                result.slope[j]=(p.gx*ty-p.gy*tx)/p.slope;
            }
            result.have_slope=true;
        }
        if(!ok) {
            result=cold_anchor(t,roots(t,anchor.count));
            if constexpr(WithGradient)
                for(int i=0;i<result.count;++i)points[i]=scalar.at(result.radii[i]);
        }
        const int slot=next_anchor;
        anchor_count=std::max(anchor_count,slot+1);
        if(++next_anchor==int(anchors.size()))next_anchor=1;
        return anchors[slot]=result;
    }
    template<bool WithGradient=true>
    Vec sample(double t,const Motion& motion,double tolerance=1e-6) {
        const C e=std::polar(1.,t);
        std::array<RadialPoint,6> points;
        auto& anchor=intersections<WithGradient>(t,e,points);
        return sample_at_roots<WithGradient>(e,motion,tolerance,anchor,points.data());
    }
    template<bool WithGradient,bool IncludeLimb=true>
    Vec sample_at_roots(C e,const Motion& motion,double tolerance,Anchor& anchor,
                        const RadialPoint* points) {
        Vec v{};
        radial_area_error=0.;
        for(int i=0;i<anchor.count;i+=2) {
            const double lo=anchor.radii[i],hi=anchor.radii[i+1];
            v[0]+=(hi-lo)*(.5*hi+.5*lo);
            if constexpr(!WithGradient)radial_area_error+=scalar_pair_uncertainty(lo,hi,e);
        }
        if constexpr(WithGradient) {
          tangent_absolute={};
          for (int i=0;i<anchor.count;++i) {
            const double r=anchor.radii[i],sign=(i%2)?1.:-1.;
            const auto& p=points[i];
            const double gx=p.gx,gy=p.gy,alpha=-sign*r/p.slope;
            const double cs=e.real(),sn=e.imag(),ir=p.ir,n=1-m;
            const double jx=cs*p.vr-sn*p.vi,jy=sn*p.vr+cs*p.vi;
            const double eps=std::numeric_limits<double>::epsilon();
            const double noise=16*eps*(1+r+m*ir+std::abs(X)+std::abs(Y)+n*(std::abs(jx)+std::abs(jy)));
            radial_area_error+=2*std::abs(alpha)*(std::abs(gx*gx+gy*gy-rho*rho)+noise*(2*rho+noise))
                +8*eps*r*(1+r);
            const double angular_term=alpha*(gy*((r-m*ir)-r*p.radial_real)+gx*r*p.radial_imag);
            anchor.slope[i]=angular_term/(sign*r);
            // Dot products in the ray frame share the inverse lens pole and its
            // square with the Newton step and avoid rotating each partial.
            const double dm=1/((1+q)*(1+q));
            const Motion fixed{{-alpha*(cs*gx-sn*gy),-alpha*(sn*gx+cs*gy),-alpha*rho,
                alpha*dm*(gx*(a*cs-ir+p.vr)+gy*(-a*sn+p.vi)),
                -alpha*(gx*(n*cs+cs*p.radial_real-sn*p.radial_imag)
                       +gy*(-n*sn+sn*p.radial_real+cs*p.radial_imag))}};
            for (size_t j=0;j<motion.size();++j) {
                const double change=angular_term*motion[j];
                v[j+1]+=change;
                v[j+1]+=fixed[j];
                tangent_absolute[j]+=std::abs(change)+std::abs(fixed[j]);
            }
          }
          anchor.have_slope=true;
        }
        if constexpr(IncludeLimb)if(limb_c!=0.) {
            const double norm=1.-limb_c/3.;
            const double u=(1.-limb_c)/norm,w=limb_c/norm;
            radial_area_error*=std::abs(u)+std::abs(w);
            for(double& component:v)component*=u;
            limb_node_error={};
            for(int i=0;i<anchor.count;i+=2) {
                linear_limb::RadialPair pair(anchor.radii[i],anchor.radii[i+1],e,a,m,q,rho,X,Y);
                const auto result=pair.integrate<WithGradient>(motion,.125*tolerance);
                for(size_t k=0;k<(WithGradient?6:1);++k) {
                    v[k]+=w*result.integral[k];
                    limb_node_error[k]+=std::abs(w)*result.error[k];
                }
            }
        }
        return v;
    }
    // Polish the physical fold on the lens map, independent of its seed.
    template<bool WithGradient,class L>
    bool contact_steps(L t,L r,long double lo,long double hi,
                        int count_change,double& angle,int max_iterations=20) {
        using Z=std::complex<L>;
        const auto inner=[](Z v,Z u){return v.real()*u.real()+v.imag()*u.imag();};
        const L s=a,M=m,N=1-M,h=rho;
        if(!(r>0) || !std::isfinite(r))return false;
        for(int iter=0;iter<max_iterations;++iter) {
            const Z u=std::polar(L(1),t),I(0,1),b=r-s*u;
            // The map and its two derivatives share the same lens pole.
            const L norm=std::norm(b);
            const L inverse=1/norm;
            const Z inverse_b=std::isnormal(norm) && std::isfinite(inverse) ?
                Z(b.real()*inverse,-b.imag()*inverse) : L(1)/b;
            const Z j=u*inverse_b,j2=j*inverse_b,j3=j2*inverse_b;
            const Z g=u*(r-M/r)-N*j-Z(X,Y);
            const Z gr=u*(1+M/(r*r))+N*j2;
            const Z gt=I*(u*(r-M/r)-N*r*j2);
            const Z grr=-2*M*u/(r*r*r)-2*N*j3;
            const Z grt=I*(u*(1+M/(r*r))+N*(r+s*u)*j3);
            const L f=(std::norm(g)-h*h)/2,fr=inner(g,gr),ft=inner(g,gt);
            const L frr=std::norm(gr)+inner(g,grr),frt=inner(gt,gr)+inner(g,grt);
            const L det=ft*frr-fr*frt;
            const L dt=(fr*fr-f*frr)/det,dr=(frt*f-ft*fr)/det;
            if(!std::isfinite(dt) || !std::isfinite(dr) || std::abs(dr)>.4L*r ||
               t+dt<lo || t+dt>hi)break;
            if constexpr(std::is_same_v<L,double>){
                if(std::abs(dt)<1e-11 && std::abs(dr)<1e-11*(1+r))
                    return contact_steps<WithGradient,long double>(t+dt,r+dr,lo,hi,count_change,angle,6);
            } else if(std::abs(dt)<=2e-15L && std::abs(dr)<=2e-15L*(1+r)) {
                // Reject spurious stationary points (especially near a lens pole).
                const L eps=128*std::numeric_limits<L>::epsilon();
                const L noise=eps*(1+r+M/r+N*std::abs(j)+std::abs(Z(X,Y)));
                if(std::abs(std::abs(g)-h)>noise+std::abs(gt)*2e-15L+
                       std::abs(gr)*2e-15L*(1+r))break;
                const L slope_noise=noise*std::abs(gr)+eps*std::abs(g)*
                    (1+M/(r*r)+N*std::abs(j2));
                if(std::abs(fr)>slope_noise+2e-15L*(std::abs(frt)+(1+r)*std::abs(frr)))break;
                if(!std::isfinite(ft) || !std::isfinite(frr) || ft==0 || frr==0 ||
                   (count_change && !(-ft/frr*count_change>0)))break;
                angle=double(t);
                if constexpr(WithGradient) {
                    const L dm=1.L/((1.L+q)*(1.L+q));
                    Motion motion{{double(g.real()/ft),double(g.imag()/ft),double(h/ft),
                        double(-inner(g,dm*(s-u/r+j))/ft),
                        double(-inner(g,-N*(1.L+u*j2))/ft)}};
                    if(!std::all_of(motion.begin(),motion.end(),[](double v){return std::isfinite(v);}))break;
                    contact_motion[angle]=motion;
                }
                contact_radii[angle]=double(r);
                return true;
            }
            r+=dr;t+=dt;
        }
        return false;
    }
    template<bool WithGradient=true>
    bool polish_contact(long double t,long double r,long double lo,long double hi,
                        int count_change,double& angle,int max_iterations=20) {
        // For a continued fold, only use double to predict a better seed.
        // Small sources are sensitive to cancellation in g. Always certify
        // in extended precision and retry the original seed on failure.
        if constexpr(WithGradient) {
            if(count_change==0 && rho>=.001 &&
               contact_steps<true,double>(double(t),double(r),lo,hi,count_change,angle,7))return true;
        }
        return contact_steps<WithGradient,long double>(t,r,lo,hi,count_change,angle,max_iterations);
    }
    template<bool WithGradient=true>
    bool contact(double lo,double hi,const std::vector<double>& radii,int count_change,double& angle) {
        for(size_t i=1;i<radii.size();++i)
            if(polish_contact<WithGradient>(.5*(lo+hi),.5*(radii[i-1]+radii[i]),lo,hi,count_change,angle))return true;
        return false;
    }
    // At an isolated discriminant direction the coalescing radii are a
    // repeated root of the sextic. Its derivative has a simple root there,
    // even when a complex sextic solver cannot separate the two images.
    template<bool WithGradient=true>
    bool projected_contact(double bearing,double window,int count_change,double& angle) {
        const C e=std::polar(1.,bearing),z(X,Y);
        // Project the nearest centre image onto this ray. One radial
        // least-squares step estimates the stationary radius at the fold.
        double best=INFINITY,r0=0.;
        for(size_t i=0;i<num_center_images;++i) {
            const C v=center_images[i]*std::conj(e);
            if(v.real()>0 && std::abs(v.imag())<best) {
                best=std::abs(v.imag());
                r0=v.real();
            }
        }
        if(r0>0) {
            const auto p=ray_point(r0,e);
            const double r=r0-dot(p.offset,p.radial)/std::norm(p.radial);
            if(r>0 && std::abs(r-r0)<.5*r0 && std::abs(mapped(r,e))<=2*rho &&
               polish_contact<WithGradient>(bearing,r,static_cast<long double>(bearing)-window,
                       static_cast<long double>(bearing)+window,count_change,angle,6))return true;
        }
        const std::array<C,4> n{{m*a*e*e,(a*z-1.)*e,-(a*e*e+z),e}};
        double c[7]{},derivative[6]{},zeros[10]{};
        for(int i=0;i<=3;++i)for(int j=0;j<=3;++j)c[i+j]+=dot(n[i],n[j]);
        c[2]-=rho*rho*a*a;c[3]+=2*rho*rho*a*e.real();c[4]-=rho*rho;
        for(int k=1;k<=6;++k)derivative[k-1]=k*c[k];
        // At a simple fold P and P' share one radius. The linear
        // Euclidean remainder gives a proposal without solving the quintic.
        // Only the physical fold polish accepts it, as for quintic seeds.
        std::array<double,7> dividend,divisor{};
        std::copy_n(c,7,dividend.begin());
        std::copy_n(derivative,6,divisor.begin());
        for(int degree=5;degree>=2;--degree) {
            if(!std::isfinite(divisor[degree]) || divisor[degree]==0)break;
            for(int k=degree+1;k>=degree;--k) {
                const double factor=dividend[k]/divisor[degree];
                for(int j=0;j<degree;++j)dividend[k-degree+j]-=factor*divisor[j];
            }
            dividend.swap(divisor);
            if(degree==2 && divisor[1]!=0) {
                const double seed=-divisor[0]/divisor[1];
                if(seed>0 && std::abs(mapped(seed,e))<=2*rho &&
                   polish_contact<WithGradient>(bearing,seed,static_cast<long double>(bearing)-window,
                       static_cast<long double>(bearing)+window,count_change,angle,6))return true;
            }
        }
        if(!stationary_work)stationary_work=gsl_poly_complex_workspace_alloc(6);
        if(!stationary_work)return false;
        const int status=gsl_poly_complex_solve(derivative,6,stationary_work,zeros);
        if(status)return false;
        std::array<std::pair<double,int>,5> seeds;
        for(int k=0;k<5;++k) {
            const double r=zeros[2*k];
            const double residual=r>0 ? std::abs(std::abs(mapped(r,e))-rho) : INFINITY;
            seeds[k]={std::isfinite(residual)?residual:INFINITY,k};
        }
        std::sort(seeds.begin(),seeds.end());
        for(const auto& seed:seeds) {
            const int k=seed.second;
            if(polish_contact<WithGradient>(bearing,zeros[2*k],static_cast<long double>(bearing)-window,
                              static_cast<long double>(bearing)+window,count_change,angle))return true;
        }
        return false;
    }

    template<bool WithGradient=true>
    std::vector<double> exact_cuts(std::vector<int>* sector_counts=nullptr) {
        std::vector<double> bearings;
        auto gaps=projection::exact_angular_witnesses(a,m,X,Y,rho,&bearings);
        if(!gaps)throw std::runtime_error("unresolved angular discriminant");
        if(bearings.empty())return {0.,2*pi};
        // Begin in an open sector so a physical contact at theta=0 is an
        // ordinary interior cut. The seam may be held fixed in the derivative.
        const double seam=gaps->front();
        for(auto& t:bearings)if(t<=seam)t+=2*pi;
        std::sort(bearings.begin(),bearings.end());
        std::vector<double> c{seam};
        int prev=positive_root_count(seam);
        if(sector_counts)sector_counts->push_back(prev);
        for(size_t i=0;i<bearings.size();++i) {
            const auto bearing=bearings[i];
            const auto next=i+1<bearings.size()?bearings[i+1]:seam+2*pi;
            const auto left=i?bearings[i-1]:seam;
            const int cur=positive_root_count(.5*(bearing+next));
            if(cur!=prev) {
                double t;
                const double window=std::min(1e-9,.25*std::min(bearing-left,next-bearing));
                if(std::abs(cur-prev)!=2 || !projected_contact<WithGradient>(bearing,window,cur-prev,t))
                    throw std::runtime_error("unresolved isolated physical contact");
                c.push_back(t);
                if(sector_counts)sector_counts->push_back(cur);
            }
            prev=cur;
        }
        c.push_back(seam+2*pi);
        return c;
    }
    // A scan brackets changes in root count; it does not certify coverage.
    template<bool WithGradient=true>
    std::vector<double> cuts(int n,std::vector<double> angles={}) {
        const auto candidates=projection::angular_candidates<long double>(a,m,X,Y,rho);
        {
            // The two adjacent cell midpoints straddle each projected event. A
            // change of positive root count selects the physical ray and brackets
            // a contact solve; the polynomial candidate is never used as a cut.
            for (size_t i=0;i<candidates.size();++i) {
                const double right=i+1<candidates.size()?candidates[i+1]:candidates[0]+2*pi;
                double midpoint=.5*(candidates[i]+right);
                if (midpoint>=2*pi)midpoint-=2*pi;
                angles.push_back(midpoint);
            }
        }
        for (int i=0;i<=n;++i)angles.push_back(2*pi*i/n);
        std::sort(angles.begin(),angles.end());
        angles.erase(std::unique(angles.begin(),angles.end()),angles.end());
        std::vector<double> c{0};
        auto prev=positive_root_count(0.);
        for (size_t i=1;i<angles.size();++i) {
            double hi=angles[i];auto cur=positive_root_count(hi);
            if (cur!=prev) {
                if (std::abs(int(cur)-int(prev))!=2)
                    throw std::runtime_error("multiple contacts in angular bracket");
                double lo=angles[i-1];
                bool ok=false;
                double angle=0;
                // A projected direction is already close to the stationary
                // root. Use it only as a seed and require the physical fold
                // with the observed birth/death sign inside this bracket.
                for(auto it=std::lower_bound(candidates.begin(),candidates.end(),lo);
                    it!=candidates.end() && *it<hi;++it) {
                    const double window=std::min(*it-lo,hi-*it);
                    if(projected_contact<WithGradient>(*it,window,cur-prev,angle)){ok=true;break;}
                }
                for (int j=0;!ok && j<=4;++j) {
                    if (j==0 || j==4) {
                        const auto extra=roots(prev>cur?lo:hi,std::max(prev,cur));
                        ok=contact<WithGradient>(lo,hi,extra,cur-prev,angle);
                        if (ok) break;
                        if(j==4 && projected_contact<WithGradient>(.5*(lo+hi),.5*(hi-lo),cur-prev,angle)) {
                            ok=true;break;
                        }
                    }
                    if(j==4)break;
                    const double mid=.5*(lo+hi);
                    if (positive_root_count(mid)==prev)lo=mid;else hi=mid;
                }
                // A shrinking count bracket alone supplies no contact motion.
                // Another angular chart can resolve this fold directly.
                if(!ok)throw std::runtime_error("unresolved angular fold bracket");
                if(crossings_at_fold(angle,contact_radii.at(angle))!=std::min(prev,cur))
                    throw std::runtime_error("inconsistent crossing count at angular contact");
                c.push_back(angle);
            }
            prev=cur;
        }
        c.push_back(2*pi);
        return c;
    }
    // Linearize the ray's lens map at an image or fold witness. The
    // intersections of that line with the source disk seed the two roots.
    bool projected_pair(C e,double seed,double& lo,double& hi) const {
        if(!(seed>0.))return false;
        const auto p=ray_point(seed,e);
        const double normal=std::norm(p.radial);
        const double perp=std::imag(std::conj(p.radial)*p.offset);
        const double width2=rho*rho*normal-perp*perp;
        if(!(width2>0.))return false;
        const double center=seed-dot(p.offset,p.radial)/normal;
        const double width=std::sqrt(width2)/normal;
        lo=center-width;hi=center+width;
        return true;
    }
    Anchor sector_anchor(double midpoint,int count,double left,double right) {

        const C e=std::polar(1.,midpoint);
        const auto ray=scalar_ray(e);
        Anchor found;
        found.angle=midpoint;
        const auto try_pair=[&](double r) {
            double lo,hi;
            if(!projected_pair(e,r,lo,hi) || !ray.polish_pair(lo,hi,nullptr))return;
            // Distinct intervals need separation beyond the root tolerance.
            const double guard=4e-13*(1+hi);
            if(!(hi-lo>guard))return;
            int i=0;
            while(i<found.count && found.radii[i+1]+guard<lo)i+=2;
            if(i<found.count && !(hi+guard<found.radii[i]))return;
            for(int k=found.count-1;k>=i;--k)found.radii[k+2]=found.radii[k];
            found.radii[i]=lo;found.radii[i+1]=hi;
            found.count+=2;
        };
        for(size_t k=0;k<num_center_images;++k) {
            try_pair(dot(center_images[k],e));
            if(found.count==count)return found;
        }
        for(double r:{left,right}) {
            try_pair(r);
            if(found.count==count)return found;
        }
        // A sector can contain intervals attached to folds farther away
        // than its two immediate neighbours. Reuse those known radii too.
        for(const auto& fold:contact_radii) {
            if(fold.second==left || fold.second==right)continue;
            try_pair(fold.second);
            if(found.count==count)return found;
        }
        return cold_anchor(midpoint,roots(midpoint,count));
    }
    // A sector bracketed by empty sectors contains a single radial interval
    // which closes at both ends. Its width has a square-root factor at each
    // contact. In theta=lo+length*sin²(x/2) the area integrand vanishes at
    // both ends and continues evenly across them. Successive Chebyshev
    // rules of the second kind reuse every previous interior node.
    template<bool WithLimb=false,bool WithGradient=false>
    std::optional<double> isolated_area(double lo,double length,double left,double right,
                                        double midpoint,double tol,double& error,
                                        const Motion& dleft={},const Motion& dright={},
                                        Vec* values=nullptr,Vec* errors=nullptr,double roundoff=0.) {
        constexpr int limit=32;
        struct Node {double fraction,sine;};
        static const auto nodes=[] {
            std::array<Node,limit> rule{};
            for(int i=1;i<limit;++i) {
                const double x=pi*i/limit,s=std::sin(.5*x);
                rule[i]={s*s,std::sin(x)};
            }
            return rule;
        }();
        const C e=std::polar(1.,midpoint);
        std::array<RadialPoint,2> endpoints;
        const auto polish_pair=[&](const ScalarRay& ray,double& r0,double& r1) {
            return ray.polish_pair(r0,r1,WithGradient ? endpoints.data() : nullptr) && r0<r1;
        };
        const auto solve_pair=[&](double angle,const ScalarRay& ray,double& r0,double& r1) {
            const auto pair=roots(angle,2);
            r0=pair[0];r1=pair[1];
            if constexpr(WithGradient)endpoints={ray.at(r0),ray.at(r1)};
        };
        const auto central_ray=scalar_ray(e);
        double lower,upper;
        if(!projected_pair(e,.5*(left+right),lower,upper) || !polish_pair(central_ray,lower,upper))
            solve_pair(midpoint,central_ray,lower,upper);
        anchors[0]=Anchor{};
        anchors[0].angle=midpoint;anchors[0].count=2;
        anchors[0].radii[0]=lower;anchors[0].radii[1]=upper;
        const double bend=.5*(lower+upper-left-right),width=.5*(upper-lower);
        const double scale=length/(2*rho*rho);
        ++ray_calls;
        double sum=width*(upper+lower),previous=scale*.5*sum;
        linear_limb::IsolatedRule<limit,WithGradient> limb;
        const double norm=WithLimb ? 1.-limb_c/3. : 1.;
        const double uniform_weight=WithLimb ? (1.-limb_c)/norm : 1.;
        const double limb_weight=WithLimb ? limb_c/norm : 0.;
        const auto radial_moment=[&](int index,double r0,double r1,C direction) {
            if constexpr(WithLimb && !WithGradient)
                limb.set(index,{r0,r1,direction,a,m,q,rho,X,Y},.125*tol);
        };
        if constexpr(WithLimb && !WithGradient) {
            radial_moment(limit/2,lower,upper,e);
            previous=scale*.5*(uniform_weight*sum+limb_weight*limb.sum(2).integral[0]);
        }
        // At a moving fold both radii approach the same limiting value.
        // Differentiating the moving sector preserves its square-root width,
        // so all five tangents can use the same nested nodes as the area.
        Motion tangent_sum{},tangent_absolute_sum{},last_tangent{},last_defect{};
        last_defect.fill(INFINITY);
        double radius_error=0.;
        // The square-root brightness and its moving-sector derivatives vanish
        // quadratically at the two contacts. Store their coefficients on the
        // same nodes as the linearly vanishing uniform chord.
        Motion stretch{};
        if constexpr(WithGradient)
            for(size_t h=0;h<5;++h)stretch[h]=(dright[h]-dleft[h])/length;
        const auto add_tangent=[&](int index,C direction,double v,double sine,double r0,double r1) {
            auto& anchor=anchors[0];
            anchor.radii[0]=r0;anchor.radii[1]=r1;
            Motion motion{};
            for(size_t h=0;h<5;++h)motion[h]=dleft[h]*(1.-v)+dright[h]*v;
            const auto flux=sample_at_roots<true,false>(direction,motion,tol,anchor,endpoints.data());
            if constexpr(WithLimb) {
                const linear_limb::RadialPair pair(r0,r1,direction,a,m,q,rho,X,Y);
                const auto weighted=pair.integrate<true>(motion,.125*tol);
                auto& node=limb.nodes[index];
                node.integral[0]=weighted.integral[0];
                node.error[0]=weighted.error[0];
                for(size_t h=0;h<5;++h) {
                    const double transport=weighted.integral[0]*stretch[h];
                    const double tangent=weighted.integral[h+1]+transport;
                    node.integral[h+1]=tangent;
                    node.error[h+1]=weighted.error[h+1]+std::abs(stretch[h])*weighted.error[0]+
                        roundoff*(std::abs(weighted.integral[h+1])+std::abs(transport)+std::abs(tangent));
                }
            }
            // Only the uniform brightness is nonzero at an exact crossing.
            // For its square-root part, include the residual brightness allowed
            // by the lens-map subtraction and the two polished endpoints.
            double boundary_weight=std::abs(uniform_weight);
            if constexpr(WithLimb) {
                double brightness_error=0.;
                for(size_t k=0;k<endpoints.size();++k) {
                    const auto& p=endpoints[k];
                    const double r=anchor.radii[k];
                    const double map_error=32*std::numeric_limits<double>::epsilon()*
                        (1.+r+m*p.ir+std::abs(X)+std::abs(Y)+(1.-m)*(std::abs(p.vr)+std::abs(p.vi)));
                    const double residual=std::abs(p.gx*p.gx+p.gy*p.gy-rho*rho)
                        +map_error*(2*rho+map_error);
                    brightness_error=std::max(brightness_error,residual);
                }
                boundary_weight+=std::abs(limb_weight)*std::min(1.,std::sqrt(brightness_error)/rho);
            }
            for(size_t h=0;h<5;++h) {
                const double jacobian=flux[0]*stretch[h];
                const double term=flux[h+1]+jacobian;
                tangent_sum[h]+=sine*term;
                tangent_absolute_sum[h]+=sine*boundary_weight*(std::abs(term)+tangent_absolute[h]+std::abs(jacobian));
            }
            radius_error+=sine*radial_area_error;
        };
        if constexpr(WithGradient) {
            add_tangent(limit/2,e,.5,1.,lower,upper);
            typename decltype(limb)::Node initial;
            if constexpr(WithLimb) {
                initial=limb.sum(2);
                previous=scale*.5*(uniform_weight*sum+limb_weight*initial.integral[0]);
            }
            for(size_t h=0;h<5;++h) {
                last_tangent[h]=scale*.5*uniform_weight*tangent_sum[h];
                if constexpr(WithLimb)last_tangent[h]+=scale*.5*limb_weight*initial.integral[h+1];
            }
        } else radius_error=scalar_pair_uncertainty(lower,upper,e);
        const Anchor middle_anchor=anchors[0];
        double previous_change=INFINITY;
        for(int n=4;n<=limit;n*=2) {
            const int stride=limit/n;
            // Each refinement adds 2, 4, 8 or 16 independent rays. Sum
            // them in the original order.
            const int count=std::min(n/2,4);
            for(int start=stride;start<limit;start+=8*stride) {
                ScalarRay rays[4];
                C directions[4];
                double radii[8],centers[4],angles[4];
                for(int j=0;j<count;++j) {
                    const auto [v,sine]=nodes[start+2*j*stride];
                    angles[j]=lo+length*v;
                    centers[j]=left+(right-left)*v+bend*sine*sine;
                    radii[2*j]=centers[j]-width*sine;
                    radii[2*j+1]=centers[j]+width*sine;
                    directions[j]=std::polar(1.,angles[j]);
                    rays[j]=scalar_ray(directions[j]);
                }
                bool packed=false;
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
                if(projection::fast_vector_filter_available()) {
                    if(count==2) {
                        rays[2]=rays[0];rays[3]=rays[1];
                        std::copy_n(radii,4,radii+4);
                    }
                    packed=polish_four(rays,radii);
                }
#endif
                for(int j=0;j<count;++j) {
                    const int i=start+2*j*stride;
                    const auto [v,sine]=nodes[i];
                    const C direction=directions[j];
                    const auto& ray=rays[j];
                    double r0=radii[2*j],r1=radii[2*j+1];
                    ++ray_calls;
                    if(packed) {
                        if constexpr(WithGradient)endpoints={ray.at(r0),ray.at(r1)};
                    } else if(!polish_pair(ray,r0,r1) &&
                              !(projected_pair(direction,centers[j],r0,r1) && polish_pair(ray,r0,r1)))
                        solve_pair(angles[j],ray,r0,r1);
                    if constexpr(WithLimb && !WithGradient)radial_moment(i,r0,r1,direction);
                    sum+=sine*(r1-r0)*(.5*r1+.5*r0);
                    if constexpr(WithGradient) {
                        add_tangent(i,direction,v,sine,r0,r1);
                    } else radius_error+=sine*scalar_pair_uncertainty(r0,r1,direction);
                }
            }
            double area=scale*sum/n,inner_error=0.;
            typename decltype(limb)::Node weighted;
            if constexpr(WithLimb) {
                weighted=limb.sum(n);
                area=uniform_weight*area+limb_weight*(scale/n)*weighted.integral[0];
                inner_error=std::abs(limb_weight)*(scale/n)*weighted.error[0];
            }
            const double change=std::abs(area-previous);
            const double target=tol*(.001+pi/2+std::abs(area));
            bool tangents_done=true;
            if constexpr(WithGradient) {
                for(size_t h=0;h<5;++h) {
                    double tangent=(scale/n)*uniform_weight*tangent_sum[h];
                    double weighted_error=0.;
                    if constexpr(WithLimb) {
                        tangent+=(scale/n)*limb_weight*weighted.integral[h+1];
                        weighted_error=(scale/n)*std::abs(limb_weight)*weighted.error[h+1];
                    }
                    const double delta=tangent-last_tangent[h];
                    const double signed_change=h==2 ? delta-2*(area-previous)/rho : delta;
                    const double normalized=h==2 ? tangent-2*area/rho : tangent;
                    const double defect=std::abs(WithLimb?signed_change:delta);
                    const double budget=tol*(.001+pi/2+std::abs(WithLimb?normalized:tangent));
                    if(!(defect<=budget && (defect<=.25*last_defect[h] || last_defect[h]<=budget)))
                        tangents_done=false;
                    (*values)[h+1]=tangent;
                    (*errors)[h+1]=4*std::abs(signed_change)+weighted_error+
                        roundoff*(scale/n)*tangent_absolute_sum[h];
                    last_tangent[h]=tangent;
                    last_defect[h]=defect;
                }
            }
            if(tangents_done && n>=8 && change<=target && (change<=.25*previous_change || previous_change<=target)) {
                error=4*change+inner_error+scale*radius_error/n*
                    (std::abs(uniform_weight)+std::abs(limb_weight));
                if constexpr(WithGradient)
                    (*errors)[3]+=2*(roundoff*std::abs(area)+inner_error+scale*radius_error/n*
                        (std::abs(uniform_weight)+std::abs(limb_weight)))/rho;
                return area;
            }
            previous_change=change;
            previous=area;
        }
        if constexpr(WithGradient)anchors[0]=middle_anchor;
        return std::nullopt;
    }
    // theta=lo+(hi-lo)sin^2(u/2) regularizes both ends of each angular interval.
    template<bool WithGradient=true>
    Vec adapt(const std::vector<double>& c,double tol,const std::vector<int>& proven_counts={}) {
        using K=boost::math::quadrature::gauss_kronrod<double,15>;
        using G=boost::math::quadrature::gauss<double,7>;
        // Every sector starts on [0,pi] in the regularized coordinate.
        // Reuse the first five levels of dyadic panels, including both
        // sine evaluations. Construct midpoints in the same order as step().
        const auto mapped_node=[](double x) {
            const double u=std::sin(.5*x);
            return std::array<double,2>{u*u,std::sin(x)};
        };
        static const auto panel_nodes=[&] {
            std::array<std::array<std::array<double,2>,15>,31> nodes{};
            const auto fill=[&](auto&& self,double lo,double hi,size_t panel)->void {
                if(panel>=nodes.size())return;
                const double mid=.5*(lo+hi),half=.5*(hi-lo);
                for(int i=-7;i<=7;++i)
                    nodes[panel][i+7]=mapped_node(mid+half*(i<0?-1.:1.)*K::abscissa()[std::abs(i)]);
                self(self,lo,mid,2*panel+1);
                self(self,mid,hi,2*panel+2);
            };
            fill(fill,0.,pi,0);
            return nodes;
        }();
        // An embedded 7/15 difference can cancel across a narrow feature.
        // Test both parities of the high Legendre moments on the same nodes.
        // K15 is exact through degree 23, so for polynomials through degree
        // ten both moments vanish by orthogonality.
        static const auto tail=[] {
            std::array<std::array<double,2>,15> terms{};
            for(int i=-7;i<=7;++i) {
                const double x=(i<0?-1.:1.)*K::abscissa()[std::abs(i)];
                double p=1.,q=x;
                for(int n=2;n<=13;++n) {
                    const double next=((2*n-1)*x*q-(n-1)*p)/n;
                    p=q;
                    q=next;
                }
                terms[i+7]={p,q};
            }
            return terms;
        }();
        using Extension=ExtendedAngularRule;
        // An extended panel pays off mainly for sources larger than the
        // smaller Einstein radius. Avoid the resonant regime where the
        // central and planetary caustics can overlap. This approximate
        // displacement selects work only. Every fold proof remains required.
        const bool try_extension=WithGradient && rho*rho>std::min(m,1.-m) &&
            2*rho<std::abs(a-1/a);
        static const auto extended_nodes=[&] {
            std::array<std::array<std::array<double,2>,16>,31> nodes{};
            const auto fill=[&](auto&& self,double lo,double hi,size_t panel)->void {
                if(panel>=nodes.size())return;
                const double mid=.5*(lo+hi),half=.5*(hi-lo);
                for(int i=-15;i<=15;i+=2)
                    nodes[panel][(i+15)/2]=mapped_node(mid+half*(i<0?-1.:1.)*Extension::nodes[std::abs(i)]);
                self(self,lo,mid,2*panel+1);
                self(self,mid,hi,2*panel+2);
            };
            fill(fill,0.,pi,0);
            return nodes;
        }();
        // The degree-24 and degree-25 Legendre moments vanish for
        // polynomials through degree 22 on the extended rule.
        static const auto extended_tail=[] {
            std::array<std::array<double,2>,31> terms{};
            for(int i=-15;i<=15;++i) {
                const double x=(i<0?-1.:1.)*Extension::nodes[std::abs(i)];
                double p=1.,q=x;
                for(int n=2;n<=25;++n) {
                    const double next=((2*n-1)*x*q-(n-1)*p)/n;
                    p=q;
                    q=next;
                }
                terms[i+15]={p,q};
            }
            return terms;
        }();
        Vec val{};
        Vec errors{};
        // Cancellation in the lens map is amplified when its offset is
        // divided by a small source radius. Charge this even if two rules
        // agree to machine precision on a regularized panel.
        const double map_roundoff=64*std::numeric_limits<double>::epsilon()*
            (1.+(1.+a+std::abs(X)+std::abs(Y))/rho);
        std::vector<int> observed_counts;
        const auto& sector_counts=proven_counts.empty()?observed_counts:proven_counts;
        if(proven_counts.empty()) {
            observed_counts.reserve(c.size()-1);
            for(size_t j=1;j<c.size();++j)
                observed_counts.push_back(positive_root_count(.5*(c[j-1]+c[j])));
        }
        if(sector_counts.front()!=sector_counts.back())
            throw std::runtime_error("inconsistent periodic half-ray count");
        // The radial image continues across the artificial periodic seam.
        // Integrate its complete angular support between physical folds.
        const bool merge_seam=c.size()>2 && sector_counts.front()>0;
        int first_count = -1, previous_count = -1;
        for (size_t j=merge_seam?2:1;j<c.size();++j) {
            anchor_count=1;next_anchor=1;
            const bool wrapped=merge_seam && j+1==c.size();
            const double right_contact=wrapped?c[1]:c[j];
            const double end=wrapped?right_contact+2*pi:right_contact;
            const double length=end-c[j-1];
            Motion left{},right{};
            if constexpr(WithGradient) {
                left=contact_motion[c[j-1]];
                right=contact_motion[right_contact];
            }
            const double midpoint=.5*(c[j-1]+end);
            const int count=sector_counts.empty()?positive_root_count(midpoint):sector_counts[j-1];
            if(wrapped && proven_counts.empty() && positive_root_count(midpoint)!=count)
                throw std::runtime_error("inconsistent merged half-ray count");
            if (first_count < 0) first_count = count;
            if (previous_count >= 0 && std::abs(count-previous_count) != 2)
                throw std::runtime_error("inconsistent half-ray fold multiplicity");
            if (j+1 == c.size() && (wrapped?std::abs(count-first_count)!=2:count!=first_count))
                throw std::runtime_error("inconsistent periodic half-ray count");
            previous_count = count;
            // No occupied radial intervals on this component of the
            // projection. Its area and shape derivatives are zero.
            if (count==0) continue;
            if(count==2 && j>1 && (wrapped || j+1<c.size()) &&
               sector_counts[j-2]==0 && sector_counts[wrapped?1:j]==0) {
                double error=0.;
                const auto r0=contact_radii.at(c[j-1]),r1=contact_radii.at(right_contact);
                Vec tangent_values{},tangent_errors{};
                const auto integrate_pair=[&](auto has_limb) {
                    return isolated_area<decltype(has_limb)::value,WithGradient>(
                        c[j-1],length,r0,r1,midpoint,tol,error,left,right,
                        &tangent_values,&tangent_errors,map_roundoff);
                };
                const auto area=limb_c==0.?integrate_pair(std::false_type{}):integrate_pair(std::true_type{});
                if(area) {
                    val[0]+=*area;errors[0]+=error+map_roundoff*std::abs(*area);
                    if constexpr(WithGradient)for(size_t h=1;h<val.size();++h) {
                        val[h]+=tangent_values[h];errors[h]+=tangent_errors[h];
                    }
                    continue;
                }
                // The midpoint pair is already in anchors[0].
            } else {
                const double r0=j>1?contact_radii.at(c[j-1]):0.;
                const double r1=wrapped || j+1<c.size()?contact_radii.at(right_contact):0.;
                anchors[0]=sector_anchor(midpoint,count,r0,r1);
            }
            constexpr int components=WithGradient?6:1;
            Motion span{},stretch{};
            if constexpr(WithGradient)for(size_t axis=0;axis<span.size();++axis) {
                span[axis]=right[axis]-left[axis];
                stretch[axis]=std::abs(span[axis]/length);
            }
            const double uniform=limb_c==0.?1.:std::abs((1.-limb_c)/(1.-limb_c/3.));
            // Reuse the storage when descending into a child. A parent
            // has already made its refinement decision before recursion.
            std::array<Vec,WithGradient?15:0> samples;
            const auto step=[&](auto&& self,double lo,double hi,int depth,size_t panel)->void {
                const double mid=.5*(lo+hi),half=.5*(hi-lo);
                std::array<double,components> high{},low{},absolute{},inner_error{};
                double even=0.,odd=0.;
                double radius_error=0.;
                const auto evaluate_nodes=[&](auto extending) {
                    constexpr bool extra=decltype(extending)::value;
                    constexpr int limit=extra?15:7;
                    for (int i=-limit;i<=limit;i+=extra?2:1) {
                        const int k=std::abs(i);
                        const auto node=[&]{
                            if constexpr(extra)
                                return panel<extended_nodes.size()?extended_nodes[panel][(i+15)/2]:
                                    mapped_node(mid+half*(i<0?-1.:1.)*Extension::nodes[k]);
                            else return panel<panel_nodes.size()?panel_nodes[panel][i+7]:mapped_node(mid+half*(i<0?-1.:1.)*K::abscissa()[k]);
                        }();
                        const double w=half*.5*length*node[1]/(pi*rho*rho);
                        Motion motion{};
                        if constexpr(WithGradient)
                            for(size_t axis=0;axis<motion.size();++axis)
                                motion[axis]=left[axis]*(1-node[0])+right[axis]*node[0];
                        auto v=sample<WithGradient>(c[j-1]+length*node[0],motion,tol);
                        Motion transport{};
                        if constexpr(WithGradient)
                            for(size_t axis=0;axis<motion.size();++axis) {
                                transport[axis]=v[0]*span[axis]/length;
                                v[axis+1]+=transport[axis];
                            }
                        const double weight=w*(extra?Extension::weights[k]:K::weights()[k]);
                        even+=weight*v[0]*(extra?extended_tail[i+15][0]:tail[i+7][0]);
                        odd+=weight*v[0]*(extra?extended_tail[i+15][1]:tail[i+7][1]);
                        radius_error+=weight*radial_area_error;
                        if(limb_c!=0.) {
                            for(int h=0;h<components;++h)
                                inner_error[h]+=weight*limb_node_error[h];
                            if constexpr(WithGradient)
                                for(size_t axis=0;axis<motion.size();++axis)
                                    inner_error[axis+1]+=weight*limb_node_error[0]*
                                        stretch[axis];
                        }
                        for (int h=0;h<components;++h) {
                            const double term=weight*v[h];
                            high[h]+=term;
                            absolute[h]+=std::abs(term);
                            if constexpr(!extra && WithGradient) samples[i+7][h]=term;
                            if constexpr(!extra)if(!(k%2))low[h]+=w*G::weights()[k/2]*v[h];
                        }
                        if constexpr(WithGradient) {
                            // The two image boundaries and the two terms in a
                            // moving-contact derivative can nearly cancel even
                            // at a single node. Keep their pre-cancellation scale.
                            for(size_t axis=0;axis<motion.size();++axis)
                                absolute[axis+1]+=weight*(uniform*tangent_absolute[axis]+
                                    std::abs(transport[axis]));
                        }
                    }
                };
                evaluate_nodes(std::false_type{});
                const auto refine=[&](bool extended) {
                    // These moments detect unresolved variation, not a direct
                    // error estimate. Allow smooth tails above the local target.
                    bool split=std::max(std::abs(even),std::abs(odd))>
                        16*tol*(.001+half+std::abs(high[0]));
                    for (int h=0;h<components;++h) {
                        if (!std::isfinite(high[h]) || !std::isfinite(low[h]))
                            throw std::runtime_error("nonfinite angular ray quadrature");
                        const double defect=std::abs(high[h]-low[h]);
                        const double target=tol*(.001+half+std::abs(high[h]));
                        // A large tangent can cancel in the global sum. Cap
                        // the relative term by the flux on an extended panel.
                        if(extended && defect>tol*(.001+half+std::abs(high[0])))split=true;
                        // Refining a tangent panel cannot remove cancellation in
                        // its radial samples. Charge both the defect and the
                        // measured uncertainty to its global error budget.
                        const bool noise_limited=h>0 && depth>0 &&
                            defect<=map_roundoff*absolute[h]+inner_error[h];
                        if(defect>target && (extended || !noise_limited))split=true;
                    }
                    return split;
                };
                bool split=refine(false);
                // Prefer bisection for the first panel or a large flux
                // mismatch. Otherwise add 16 samples before splitting.
                if constexpr(WithGradient)if(split && try_extension && depth>0 &&
                    std::abs(high[0]-low[0])<1.e-3*(half+std::abs(high[0]))) {
                    low=high;high={};even=odd=0.;
                    constexpr double bound=Extension::inherited_bound;
                    for(auto& ax:absolute)ax*=bound;
                    for(auto& ax:inner_error)ax*=bound;
                    radius_error*=bound;
                    for(int i=-7;i<=7;++i){
                        const int k=std::abs(i);
                        const double ratio=Extension::weights[2*k]/K::weights()[k];
                        for(int h=0;h<components;++h)high[h]+=ratio*samples[i+7][h];
                        even+=ratio*samples[i+7][0]*extended_tail[2*i+15][0];
                        odd+=ratio*samples[i+7][0]*extended_tail[2*i+15][1];
                    }
                    evaluate_nodes(std::true_type{});
                    split=refine(true);
                }
                if (split && depth==16) throw std::runtime_error("angular refinement exhausted");
                if (split) {
                    self(self,lo,mid,depth+1,2*panel+1);
                    self(self,mid,hi,depth+1,2*panel+2);
                }
                else {
                    for (int h=0;h<components;++h) {
                        val[h]+=high[h];
                        double change=high[h]-low[h];
                        // Flux and its radius derivative use identical
                        // quadrature nodes. Include normalization in their
                        // signed defect before taking its absolute value.
                        if constexpr(WithGradient)
                            if(h==3)change-=2*(high[0]-low[0])/rho;
                        errors[h]+=4*std::abs(change)+map_roundoff*absolute[h]+inner_error[h];
                    }
                    errors[0]+=radius_error;
                    if constexpr(WithGradient)
                        errors[3]+=2*(map_roundoff*absolute[0]+inner_error[0]+radius_error)/rho;
                }
            };
            // For a wide source, a single radial interval can span most of
            // a turn. Start its gradient integral on halves, or quarters
            // when the dominant lens is more than half an Einstein radius
            // from the ray origin and the sweep exceeds three quadrants.
            // Smaller offsets give a more uniform angular sampling of the
            // main image. This skips coarse panels that usually split.
            // Keep the dyadic indices, embedded tests and depth limit of
            // the original subdivision tree.
            int depth=0;
            if constexpr(WithGradient) {
                if(try_extension && count==2 && length>pi)
                    depth=(m<.5 && a>.5 && length>1.5*pi)?2:1;
            }
            const int panels=1<<depth;
            for(int k=0;k<panels;++k)
                step(step,pi*k/panels,pi*(k+1)/panels,depth,panels-1+k);
        }
        if constexpr(WithGradient) {
            val[3]-=2*val[0]/rho;
        } else std::fill(errors.begin()+1,errors.end(),INFINITY);
        integration_error=errors;
        return val;
    }

    // A jump of two positive roots between neighbouring witnesses consumes
    // at least one zero of the signed-radius discriminant. Over a full turn
    // each nonzero double root is positive on only one of the two antipodal
    // rays. If both rays have a fold, the discriminant zero has multiplicity
    // at least two. Thus n witnessed jumps saturate a projective upper bound
    // of n (with multiplicity), including when two folds are nearly antipodal.
    bool accounts_for_projection(const std::vector<double>& cuts,bool wider,std::vector<int>& counts) {
        const size_t n=cuts.size()-2;
        const auto upper=projection::angular_root_upper_bound(a,m,X,Y,rho,wider);
        if(!upper || *upper!=static_cast<int>(n))return false;
        if(!n)return true;
        counts.resize(n+1);
        // Sample the split seam sector on its first piece; its second piece
        // has the same count once the complete circular sequence is proved.
        for(size_t i=0;i<n;++i) {
            const double mid=.5*(cuts[i]+cuts[i+1]);
            if(!(cuts[i]<mid && mid<cuts[i+1]))return false;
            counts[i]=positive_root_count(mid);
            if(i && std::abs(counts[i]-counts[i-1])!=2)return false;
        }
        counts[n]=counts[0];
        return std::abs(counts[n]-counts[n-1])==2;
    }
    std::string rejection="unresolved angular contacts";
    template<bool WithGradient>
    std::vector<double> filtered_cuts(bool wider,std::vector<int>& counts) {
        const auto boxes=projection::angular_root_boxes(a,m,X,Y,rho,wider);
        if(!boxes)throw std::runtime_error("unresolved angular projection intervals");
        const auto n=boxes->size();
        constexpr double seam=-pi/4;
        std::vector<double> cuts{seam};
        std::vector<bool> occupied(n,false);
        double left=seam;
        int prev=positive_root_count(left);
        const int initial=prev;
        counts.push_back(initial);
        for(size_t i=0;i<2*n;++i) {
            const auto& box=(*boxes)[i%n];
            const double rotation=i>=n?pi:0.;
            const double seed=box.seed+rotation;
            const double right=i+1==2*n ? seam+2*pi :
                .5*(box.hi+rotation+(*boxes)[(i+1)%n].lo+((i+1>=n)?pi:0.));
            // The box contains exactly one simple projective discriminant
            // root. A witnessed pair of positive crossings on the opposite
            // ray exhausts that root, so the count on this ray is constant.
            const int cur=i+1==2*n?initial:occupied[i%n]?prev:positive_root_count(right);
            if(cur!=prev) {
                const int change=cur-prev;
                const double width=std::min(seed-left,right-seed);
                double angle;
                if(std::abs(change)!=2 || occupied[i%n] || !(width>0))
                    throw std::runtime_error("inconsistent isolated projection direction");
                if(!projected_contact<WithGradient>(seed,width,change,angle)) {
                    const auto radii=roots(prev>cur?left:right,std::max(cur,prev));
                    if(!contact<WithGradient>(left,right,radii,change,angle))
                        throw std::runtime_error("unresolved physical projection contact");
                }
                cuts.push_back(angle);
                counts.push_back(cur);
                occupied[i%n]=true;
            }
            prev=cur;
            left=right;
        }
        if(std::find(occupied.begin(),occupied.end(),false)!=occupied.end())
            throw std::runtime_error("isolated direction missing its physical fold");
        cuts.push_back(seam+2*pi);
        return cuts;
    }
    template<bool WithGradient>
    std::vector<double> continue_cuts(const std::vector<std::pair<double,double>>& previous) {
        std::vector<double> cuts{0.};
        for(size_t i=0;i<previous.size();++i) {
            const auto [angle,radius]=previous[i];
            const double lo=i==0?0.:.5*(previous[i-1].first+angle);
            const double hi=i+1==previous.size()?2*pi:.5*(angle+previous[i+1].first);
            double contact;
            if(!polish_contact<WithGradient>(angle,radius,lo,hi,0,contact))
                throw std::runtime_error("unresolved continued angular fold");
            cuts.push_back(contact);
        }
        cuts.push_back(2*pi);
        return cuts;
    }
    template<bool WithGradient=true>
    std::optional<Vec> try_integrate(std::vector<double> witnesses, double tolerance,
                                     bool exact_witnesses=false,bool verify_projection=false,
                                     bool wider=false,
                                     const std::vector<std::pair<double,double>>* previous=nullptr) {
        support_complete=false;
        measure_scalar_roots=false;
        integration_error.fill(INFINITY);
        if(!(m>0 && m<1) || !std::isfinite(X) || !std::isfinite(Y)) {
            rejection="unrepresentable polar lens geometry";
            return std::nullopt;
        }
        try {
            contact_motion.clear();
            contact_radii.clear();
            std::vector<double> events;
            std::vector<int> counts;
            if(previous)events=continue_cuts<WithGradient>(*previous);
            else if(exact_witnesses)events=exact_cuts<WithGradient>(&counts);
            else if(verify_projection)events=filtered_cuts<WithGradient>(wider,counts);
            else events=cuts<WithGradient>(16,std::move(witnesses));
            // Traversing the full circle, every simple pair creation must be
            // balanced by a pair disappearance. Both need a physical tangent.
            if (events.size() % 2) return std::nullopt;
            for (size_t i=1; i+1<events.size(); ++i)
                if (!contact_radii.count(events[i]) || !(events[i-1]<events[i]))
                    return std::nullopt;
            if (!(events[events.size()-2]<events.back())) return std::nullopt;
            if(previous && !accounts_for_projection(events,wider,counts))
                throw std::runtime_error("unresolved angular projection coverage");
            auto integral = adapt<WithGradient>(events,tolerance,counts);
            const double allowance=std::max(value_atol,value_rtol*std::max(1.,std::abs(integral[0])));
            if(allowance>0. && std::isfinite(integral[0]) && integration_error[0]>allowance) {
                // Convert the user's absolute/relative budget to the local
                // panel scale using the measured flux. Keep all contacts and
                // sector counts, including for the stricter radial checks.
                const double tighter=std::min(.2*tolerance,.05*allowance/std::max(1.,std::abs(integral[0])));
                const auto coarse_error=integration_error;
                try {
                    measure_scalar_roots=!WithGradient;
                    const auto refined=adapt<WithGradient>(events,tighter,counts);
                    constexpr int components=WithGradient?6:1;
                    for(int i=0;i<components;++i)
                        integration_error[i]=std::max(integration_error[i],
                            std::abs(refined[i]-integral[i])-coarse_error[i]);
                    if(refined[0]>0. && integration_error[0]<coarse_error[0] &&
                       std::all_of(refined.begin(),refined.end(),[](double x){return std::isfinite(x);}))
                        integral=refined;
                    else integration_error=coarse_error;
                } catch(const std::runtime_error&) {
                    integration_error=coarse_error;
                }
            }
            if constexpr (WithGradient) {
                // Reuse the witnessed sectors when one tangent is underresolved.
                // Check the mass derivative also in reciprocal coordinates.
                const auto score=[&](const Vec& values) {
                    double worst=0.;
                    for(size_t i=1;i<values.size();++i) {
                        const double scale=i==4 && q>1. ? 1./q/q : 1.;
                        const double budget=std::max(value_atol*scale,
                            value_rtol*std::max(scale,std::abs(values[i])));
                        if(budget>0.)worst=std::max(worst,integration_error[i]/budget);
                    }
                    return worst;
                };
                // Below the lens-map roundoff scale tightening the outer
                // rule can force every inner limb evaluation into extended
                // precision. The final component budgets remain unchanged.
                const double floor=2048*std::numeric_limits<double>::epsilon()*
                    (1.+a+std::abs(X)+std::abs(Y))/rho;
                const double retry_tol=limb_c==0. ? 1.e-9 : std::max(1.e-9,floor);
                const double previous_score=retry_gradient ? score(integral) : 0.;
                if (tolerance>retry_tol && integration_error[0]<=allowance && previous_score>1.) {
                    const auto coarse = integration_error;
                    try {
                        const auto refined = adapt<true>(events, retry_tol, counts);
                        for (size_t i = 0; i < refined.size(); ++i)
                            integration_error[i] = std::max(integration_error[i],
                                std::abs(refined[i]-integral[i]) - coarse[i]);
                        if (refined[0] > 0. && integration_error[0] <= allowance &&
                            score(refined)<previous_score &&
                            std::all_of(refined.begin(), refined.end(), [](double x){ return std::isfinite(x); }))
                            integral = refined;
                        else integration_error = coarse;
                    } catch (const std::runtime_error&) {
                        integration_error = coarse;
                    }
                }
                if(retry_gradient)gradient_score=score(integral);
            }
            if (integral[0]>0 && std::all_of(integral.begin(), integral.end(),
                    [](double x){ return std::isfinite(x); })) {
                support_complete=previous || exact_witnesses || verify_projection;
                return integral;
            }
        } catch (const std::runtime_error& error) {
            // Keep the reason visible to angle-only callers.
            rejection=error.what();
        }
        integration_error.fill(INFINITY);
        return std::nullopt;
    }
};
} // namespace lcbinint::ray_experiment
