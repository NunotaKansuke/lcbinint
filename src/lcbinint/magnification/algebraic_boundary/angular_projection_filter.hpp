#pragma once
#include "triple/coefficient_ball.hpp"
#include <array>
#include <optional>
#include <type_traits>
#include <vector>

#if defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize ("no-fast-math","fp-contract=off")
#endif

namespace lcbinint::ray_experiment::projection::filter_detail {
struct AngularRootBox {double lo,seed,hi;};
using Narrow=algebraic_boundary::triple::coefficient_ball_detail::Ball<long double>;

// Binary128 centres resolve cancellations in the determinant and its
// interpolation. Positive error radii only need binary64: the radius
// formulas inflate their own rounding and every centre-to-radius cast.
struct Wide {
    __float128 value=0;
    double error=0;
    Wide()=default;
    Wide(double v):value(v) {}
    Wide(__float128 v,double r):value(v),error(r) {}
};
constexpr double wide_epsilon=0x1p-112;
constexpr double radius_epsilon=std::numeric_limits<double>::epsilon();
constexpr double radius_floor=0x1p-500;
inline double magnitude(__float128 v) {
    return std::abs(static_cast<double>(v))+std::numeric_limits<double>::min();
}
inline Wide operator-(Wide a){return {-a.value,a.error};}
inline Wide operator+(Wide a,Wide b) {
    const __float128 v=a.value+b.value;
    return {v,(a.error+b.error+wide_epsilon*magnitude(v)+radius_floor)*(1+16*radius_epsilon)};
}
inline Wide operator-(Wide a,Wide b){return a+(-b);}
inline Wide operator*(Wide a,Wide b) {
    const __float128 v=a.value*b.value;
    const double r=magnitude(a.value)*b.error+magnitude(b.value)*a.error+a.error*b.error;
    return {v,(r+wide_epsilon*magnitude(v)+radius_floor)*(1+32*radius_epsilon)};
}

// Use two x87 significands for the determinant. Binary128 remains the
// common precision for interpolation. On other long-double formats the
// determinant uses binary128 directly.
constexpr bool extended_twofold=std::numeric_limits<long double>::digits==64 &&
    std::numeric_limits<long double>::max_exponent>2048;
struct ExtendedPair {
    long double hi=0,lo=0;
    ExtendedPair()=default;
    ExtendedPair(long double h,long double l=0):hi(h),lo(l) {}
    explicit operator double() const {return static_cast<double>(hi+lo);}
};
inline ExtendedPair two_sum(long double a,long double b) {
    const long double sum=a+b,bb=sum-a;
    return {sum,(a-(sum-bb))+(b-bb)};
}
inline long double product_residual(long double a,long double b,long double product) {
    // Dekker split for a 64-bit significand. Nonfinite or out-of-range
    // intermediate values propagate an unbounded enclosure.
    constexpr long double splitter=4294967297.L;
    const long double x=splitter*a,y=splitter*b;
    const long double ah=x-(x-a),bh=y-(y-b),al=a-ah,bl=b-bh;
    return ((ah*bh-product)+ah*bl+al*bh)+al*bl;
}
struct ExtendedBall {
    ExtendedPair value{};
    double error=0;
    ExtendedBall()=default;
    ExtendedBall(double x):value{x,0} {}
    ExtendedBall(ExtendedPair x,double r):value(x),error(r) {}
};
// For nonoverlapping limbs |lo| <= u |hi|. Accumulating the low terms in
// a sum or product loses O(u^2) of the operand scale. 256 u^2 covers the
// low additions, cross products, and the omitted low-low product.
constexpr long double extended_roundoff=0x1p-120L;
inline ExtendedBall operator-(ExtendedBall a){return {{-a.value.hi,-a.value.lo},a.error};}
inline ExtendedBall operator+(ExtendedBall a,ExtendedBall b) {
    const auto sum=two_sum(a.value.hi,b.value.hi);
    const auto result=two_sum(sum.hi,(sum.lo+a.value.lo)+b.value.lo);
    const auto round=extended_roundoff*(std::abs(a.value.hi)+std::abs(b.value.hi));
    return {result,double((a.error+b.error+round+radius_floor)*(1+16*radius_epsilon))};
}
inline ExtendedBall operator-(ExtendedBall a,ExtendedBall b){return a+(-b);}
inline ExtendedBall operator*(ExtendedBall a,ExtendedBall b) {
    const long double p=a.value.hi*b.value.hi;
    const auto low=(product_residual(a.value.hi,b.value.hi,p)+a.value.hi*b.value.lo)+
        a.value.lo*b.value.hi;
    const auto r=std::abs(a.value.hi)*b.error+std::abs(b.value.hi)*a.error+a.error*b.error;
    return {two_sum(p,low),double((r+extended_roundoff*std::abs(p)+radius_floor)*(1+32*radius_epsilon))};
}
inline ExtendedBall extended_quotient(ExtendedBall a,ExtendedBall b) {
    const double lower=double(std::abs(b.value.hi)*(1-4*radius_epsilon)-b.error);
    if(!(lower>0) || !std::isfinite(lower))return {{},INFINITY};
    const long double q=a.value.hi/b.value.hi,p=q*b.value.hi;
    const auto rem=((a.value.hi-p)-product_residual(q,b.value.hi,p)+a.value.lo)-q*b.value.lo;
    const auto candidate=two_sum(q,rem/b.value.hi);
    // Bound the quotient by checking its enclosed residual.
    const auto residual=a-ExtendedBall(candidate,0)*b;
    const auto r=std::abs(residual.value.hi)+std::abs(residual.value.lo)+residual.error;
    return {candidate,double((r/lower+radius_floor)*(1+32*radius_epsilon))};
}

template<class B> inline B scale_power(B x,double factor){return B(factor)*x;}
#include "angular_projection_schur.inc"

template<class B> struct Filter {
using T=decltype(B{}.value);
using R=decltype(B{}.error);
static constexpr bool wide=std::is_same_v<B,Wide>;
static constexpr R eps=std::numeric_limits<R>::epsilon();
static constexpr R centre_eps=wide?R(wide_epsilon):eps;
using Controls=std::array<B,17>;
static bool sign_known(B x) {
    if constexpr(std::is_same_v<B,ExtendedBall>)
        return std::abs(x.value.hi)*(1-4*radius_epsilon)>x.error;
    else return x.value>x.error || x.value< -x.error;
}
static bool bounded(B x) {
    return std::isfinite(static_cast<R>(x.value)) && std::isfinite(x.error);
}
static B divide(B a,B b) {
    if constexpr(std::is_same_v<B,ExtendedBall>)return extended_quotient(a,b);
    else {
    const R mag=std::abs(static_cast<R>(b.value));
    const R lower=(wide?mag*(1-4*eps):mag)-b.error;
    if(!(lower>0) || !std::isfinite(lower))return {0,INFINITY};
    const T v=a.value/b.value;
    const R av=std::abs(static_cast<R>(v))+std::numeric_limits<R>::min();
    return {v,((a.error+av*b.error)/lower+4*centre_eps*av+
               std::numeric_limits<R>::min())*(1+32*eps)};
    }
}

// The signed radial parameter uses the unnormalised direction (1,t) or
// (-t,1). Coefficients of |N|^2-|D|^2 in that direction are enclosed
// *before* forming its discriminant, so narrow images cannot disappear
// silently in a rounded polynomial.
static B sample(int index,bool rotated,double a,double m,double X,double Y,double rho) {
    if constexpr(wide && extended_twofold) {
        const auto z=Filter<ExtendedBall>::sample_ball(index,rotated,a,m,X,Y,rho);
        const __float128 value=__float128(z.value.hi)+__float128(z.value.lo);
        const double error=double((z.error+wide_epsilon*std::abs(z.value.hi)+radius_floor)*(1+8*radius_epsilon));
        return {value,error};
    } else return sample_ball(index,rotated,a,m,X,Y,rho);
}
static B sample_ball(int index,bool rotated,B a,B m,B X,B Y,B rho) {
    const double t=(index-8)/8.;
    const double u=rotated?-t:1,v=rotated?1:t;
    const double n=1+t*t,re=u*u-v*v,im=-2*u*v;
    B b[5][5]{};
    projection_schur_matrix(u,v,n,re,im,a,m,X,Y,rho,b);
    B det(1);
    for(int k=0;k<5;++k) {
        int best=k;
        for(int i=k+1;i<5;++i)
            if(std::abs(static_cast<R>(b[i][i].value))-b[i][i].error>
               std::abs(static_cast<R>(b[best][best].value))-b[best][best].error)best=i;
        if(!sign_known(b[best][best]))return {0,INFINITY};
        if(best!=k) {
            std::swap(b[k][k],b[best][best]);
            for(int j=k+1;j<best;++j)std::swap(b[k][j],b[j][best]);
            for(int j=best+1;j<5;++j)std::swap(b[k][j],b[best][j]);
        }
        det=det*b[k][k];
        for(int i=k+1;i<5;++i){
            const B f=divide(b[k][i],b[k][k]);
            for(int j=i;j<5;++j)b[i][j]=b[i][j]-f*b[k][j];
        }
    }
    // The Schur determinant equals 6^4 times the sextic discriminant.
    // This common positive factor cancels from every sign. The dyadic
    // n has at most eight numerator bits, so n^7 is exactly representable.
    const double n2=n*n,n4=n2*n2; const B divisor(n4*n2*n);
    return divide(det,divisor);
}

// Controls of the 17 cardinal polynomials in the degree-16 Bernstein
// basis. Construct once from small integers; account for division and
// conversion to the working precision.
static const auto& weights() {
    static const auto w=[](){
        std::array<std::array<Controls,17>,2> result{};
        int ux[17],vy[17],scale[17];
        for(int j=0;j<17;++j) {
            ux[j]=j<9?4:7-2*(j-9);
            vy[j]=j<9?j-4:8;
            scale[j]=j<9?4:8;
        }
        for(int chart=0;chart<2;++chart)for(int i=0;i<17;++i) {
            // Cardinal homogeneous polynomial on 17 distinct lines:
            // product of det(direction,direction_k), k != i.
            std::array<__int128,17> b{1};
            __int128 denominator=1;
            int degree=0;
            for(int k=0;k<17;++k)if(i!=k) {
                const int lo=vy[k]-ux[k]*(chart?1:-1);
                const int hi=vy[k]*(chart?-1:1)-ux[k];
                ++degree;
                for(int j=degree;j>=1;--j)b[j]=hi*b[j-1]+lo*b[j];
                b[0]*=lo;
                denominator*=ux[i]*vy[k]-vy[i]*ux[k];
            }
            int choose=1;
            for(int j=0;j<=16;++j) {
                const T v=(T(b[j])/T(denominator)/choose)*std::ldexp(1.,16*(scale[i]==4?2:3));
                result[chart][j][i]={v,std::abs(static_cast<R>(v))*8*centre_eps};
                if(j<16)choose=choose*(16-j)/(j+1);
            }
        }
        return result;
    }();
    return w;
}

static int variations(const Controls& b,int& known) {
    // Maximise sign changes over every sign allowed by an enclosure.
    // Assigning either sign to a true zero can only increase this bound.
    int plus=0,minus=0;
    for(size_t i=0;i<b.size();++i) {
        const auto c=b[i];
        known+=sign_known(c);
        const int p=c.value < -c.error?-100:std::max(plus,minus+(i!=0));
        const int n=c.value > c.error?-100:std::max(minus,plus+(i!=0));
        plus=p;minus=n;
    }
    return std::max(plus,minus);
}
static void split(Controls b,Controls& left,Controls& right) {
    left[0]=b[0];right[16]=b[16];
    for(int k=1;k<=16;++k) {
        for(int j=0;j<=16-k;++j) {
            const B sum=b[j]+b[j+1];
            if constexpr(wide)b[j]={sum.value*.5,sum.error*.5+radius_floor};
            else b[j]=sum*B(.5);
        }
        left[k]=b[0];right[16-k]=b[16-k];
    }
}
static int upper_bound(const Controls& b,int depth,int& budget) {
    int known=0;
    const int changes=variations(b,known);
    if(changes<=1 || !known || (changes==2&&depth>=(wide?20:5)) || depth==(wide?26:14) || --budget<0)return changes;
    Controls left{},right{};
    split(b,left,right);
    // Descartes counts roots with multiplicity in the open interval.
    // Keep the unsplit bound if the subdivision seam might be a root.
    if(!sign_known(left[16]))return changes;
    const int n=upper_bound(left,depth+1,budget);
    const int m=upper_bound(right,depth+1,budget);
    return std::min(changes,n+m);
}
// A single sign variation with opposite endpoint signs isolates one simple
// real root. Its numerical seed is used only for the physical contact solve.
template<class Real>
static double bracketed_seed(const std::array<Real,17>& c) {
    Real middle=0;
    for(auto v:c)middle+=v;
    if(middle==0)return .5;
    const bool reverse=(middle>0)==(c[0]>0);
    const auto convert=[&](double t){return reverse?1./(1+t):t/(1+t);};
    // Use the half-chart containing the zero. Its power coordinate t is
    // in [0,1], so every Horner step uses the same coefficient order.
    double lo=0,hi=1;
    const Real first=c[reverse?16:0];
    const auto value=[&](double t) {
        const Real z=t,zz=z*z;
        Real even=c[reverse?0:16],odd=c[reverse?1:15];
        for(int i=2;i<=14;i+=2){
            even=even*zz+c[reverse?i:16-i];
            odd=odd*zz+c[reverse?i+1:15-i];
        }
        return (even*z+odd)*z+c[reverse?16:0];
    };
    Real left=first,right=middle;
    for(int k=0;k<8;++k) {
        const double mid=.5*(lo+hi);
        const Real f=value(mid);
        if((f>0)==(first>0)){lo=mid;left=f;}else{hi=mid;right=f;}
    }
    for(int k=0;k<6;++k) {
        if(right==left)break;
        const double x=lo+(hi-lo)*double(left/(left-right));
        if(!(x>lo && x<hi))break;
        const Real f=value(x);
        if((f>0)==(first>0)){lo=x;left=f;}else{hi=x;right=f;}
    }
    return convert((left<0?-left:left)<(right<0?-right:right)?lo:hi);
}
static double seed(const Controls& b) {
    // This estimate only seeds the physical solve inside a certified box.
    std::array<double,17> c;
    int choose=1;
    for(int i=0;i<=16;++i) {
        const double v=static_cast<double>(b[i].value);
        const double mag=std::abs(v);
        if(!(mag<=0x1p900) || (mag<0x1p-900 && b[i].value!=0)) {
            // Preserve the exponent range in exceptional geometries and
            // leave room for the binomial factors in the converted form.
            std::array<long double,17> extended;
            long double scale=0;
            for(const auto& entry:b) {
                const auto value=static_cast<long double>(entry.value);
                if(!std::isfinite(value))return .5;
                scale=std::max(scale,std::abs(value));
            }
            if(scale==0)return .5;
            int binomial=1;
            for(int j=0;j<=16;++j) {
                extended[j]=(static_cast<long double>(b[j].value)/scale)*binomial;
                if(j<16)binomial=binomial*(16-j)/(j+1);
            }
            return bracketed_seed(extended);
        }
        c[i]=v*choose;
        if(i<16)choose=choose*(16-i)/(i+1);
    }
    return bracketed_seed(c);
}
static bool isolate(const Controls& b,double lo,double hi,double offset,
                    int depth,int& budget,std::vector<AngularRootBox>& roots) {
    int known=0;
    const int changes=variations(b,known);
    if(!changes)return true;
    if(changes==1 && (b.front().value>0)!=(b.back().value>0)) {
        roots.push_back({offset+std::atan(lo),offset+std::atan(lo+(hi-lo)*seed(b)),offset+std::atan(hi)});
        return true;
    }
    if(!known || depth==26 || --budget<0)return false;
    Controls left{},right{};
    split(b,left,right);
    if(!sign_known(left.back()))return false;
    const double mid=.5*(lo+hi);
    return isolate(left,lo,mid,offset,depth+1,budget,roots) &&
           isolate(right,mid,hi,offset,depth+1,budget,roots);
}
static std::optional<int> count(double a,double m,double X,double Y,double rho,
                                std::vector<AngularRootBox>* roots=nullptr) {
    if(!(a>0 && m>0 && m<1 && rho>0) || !std::isfinite(a) ||
       !std::isfinite(X) || !std::isfinite(Y) || !std::isfinite(rho))return std::nullopt;
    int total=0,budget=128;
    Controls samples{};
    for(int k=0;k<=16;++k) {
        const int index=k<9?2*k:1+2*(k-9);
        samples[k]=sample(index,k>=9,a,m,X,Y,rho);
        if(!bounded(samples[k]))return std::nullopt;
    }
    for(bool rotated:{false,true}) {
        Controls control{};
        const auto& w=weights()[rotated];
        for(int j=0;j<=16;++j)for(int k=0;k<=16;++k)
            control[j]=control[j]+w[j][k]*samples[k];
        for(const auto c:control)if(!bounded(c))return std::nullopt;
        if(!sign_known(control.front()) || !sign_known(control.back()))return std::nullopt;
        if(roots) {
            if(!isolate(control,-1,1,rotated?std::atan(1.)*2:0.,0,budget,*roots))return std::nullopt;
        } else total+=upper_bound(control,0,budget);
    }
    return std::min(16,total);
}
};
} // namespace lcbinint::ray_experiment::projection::filter_detail

#include "angular_projection_vector_filter.hpp"

namespace lcbinint::ray_experiment::projection {
using filter_detail::AngularRootBox;
inline bool fast_vector_filter_available() {
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
           __builtin_cpu_supports("fma");
#else
    return false;
#endif
}
// Dispatch before entering any target-specific code. Both vector widths
// use the same enclosures and may decline in favour of the scalar filter.
inline std::optional<int> vector_count(double a,double m,double X,double Y,double rho,
                                       std::vector<AngularRootBox>* roots=nullptr) {
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
    if(fast_vector_filter_available())
        return filter_detail::vector_filter::count(a,m,X,Y,rho,roots);
    if(__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
        return filter_detail::avx2_filter::count(a,m,X,Y,rho,roots);
#endif
    return std::nullopt;
}
inline std::optional<std::vector<AngularRootBox>> angular_root_boxes(
    double a,double m,double X,double Y,double rho,bool wider) {
    using namespace filter_detail;
    std::vector<AngularRootBox> roots;
    if(!wider) {
        if(vector_count(a,m,X,Y,rho,&roots))return roots;
        roots.clear();
    }
    const auto complete=wider?Filter<Wide>::count(a,m,X,Y,rho,&roots):
                              Filter<Narrow>::count(a,m,X,Y,rho,&roots);
    if(!complete)return std::nullopt;
    return roots;
}
// Upper bound including multiplicities on the real projective line
// (antipodal directions represent the same signed-radius sextic).
// Wider arithmetic tightens an inconclusive bound for clustered folds.
inline std::optional<int> angular_root_upper_bound(
    double a,double m,double X,double Y,double rho,bool wider=false) {
    using namespace filter_detail;
    if(wider)return Filter<Wide>::count(a,m,X,Y,rho);
    if(auto bound=vector_count(a,m,X,Y,rho))return bound;
    return Filter<Narrow>::count(a,m,X,Y,rho);
}
}

#if defined(__GNUC__)
#pragma GCC pop_options
#endif
