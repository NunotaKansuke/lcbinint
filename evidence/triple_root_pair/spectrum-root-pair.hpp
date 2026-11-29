#pragma once
#include "geometry.hpp"
#include "gradient_quadrature.hpp"
#include <optional>
namespace lcbinint::algebraic_boundary::triple::root_pair_detail {
// Parameter jets are absent from the value instantiation. The polynomial
// builder is shared with the primal boundary, including reciprocal charts.
template<int N> struct Jet {
    double value=0;std::array<double,N> dp{};
    Jet()=default;Jet(double x):value(x){}
};
template<int N> Jet<N> operator+(Jet<N> a,const Jet<N>& b){a.value+=b.value;for(int k=0;k<N;++k)a.dp[k]+=b.dp[k];return a;}
template<int N> Jet<N> operator-(Jet<N> a){a.value=-a.value;for(auto& x:a.dp)x=-x;return a;}
template<int N> Jet<N> operator-(Jet<N> a,const Jet<N>& b){return a+(-b);}
template<int N> Jet<N> operator*(const Jet<N>& a,const Jet<N>& b){Jet<N> c(a.value*b.value);for(int k=0;k<N;++k)c.dp[k]=a.dp[k]*b.value+a.value*b.dp[k];return c;}
template<int N> Jet<N> inverse(const Jet<N>& a){Jet<N> c(1/a.value);for(int k=0;k<N;++k)c.dp[k]=-a.dp[k]*c.value*c.value;return c;}
template<int N> Jet<N> root(const Jet<N>& a){Jet<N> c(std::sqrt(a.value));for(int k=0;k<N;++k)c.dp[k]=a.dp[k]/(2*c.value);return c;}
inline std::array<double,7> shifted(const std::array<double,7>& p,double m) {
    std::array<double,7> a{};int degree=0;
    for(int j=6;j>=0;--j){for(int k=degree;k>0;--k)a[k]=a[k]*m+a[k-1];a[0]=a[0]*m+p[j];if(degree<6)++degree;}
    return a;
}
struct Equations {double e,o,em,ev,om,ov;};
inline Equations equations(const std::array<double,7>& p,double m,double v) {
    const auto a=shifted(p,m);const double v2=v*v;
    return {a[0]+v*a[2]+v2*a[4]+v2*v*a[6],a[1]+v*a[3]+v2*a[5],
        a[1]+3*v*a[3]+5*v2*a[5],a[2]+2*v*a[4]+3*v2*a[6],
        2*a[2]+4*v*a[4]+6*v2*a[6],a[3]+2*v*a[5]};
}
template<int N> struct Pair {
    Jet<N> mean,square;std::array<Jet<N>,5> quotient{};
    bool valid=false;
    bool initialize(const std::array<Jet<N>,7>& p,double lo,double hi) {
        std::array<double,7> pc{};for(int j=0;j<7;++j)pc[j]=p[j].value;
        double m=(lo+hi)*.5,v=(hi-lo)*(hi-lo)*.25;
        if(!(v>0))return false;
        for(int iteration=0;iteration<8;++iteration) {
            const auto f=equations(pc,m,v);const double det=f.em*f.ov-f.ev*f.om;
            if(!(std::abs(det)>1e-300) || !std::isfinite(det))return false;
            const double dm=(f.ev*f.o-f.ov*f.e)/det,dv=(f.om*f.e-f.em*f.o)/det;
            m+=dm;v+=dv;
            if(!(v>0) || std::abs(m-(lo+hi)*.5)>.01*(hi-lo) || std::abs(v-(hi-lo)*(hi-lo)*.25)>.01*(hi-lo)*(hi-lo))return false;
            if(std::abs(dm)<1e-12*(1+std::abs(m)) &&
               std::abs(dv)<1e-12*(1+m*m))break;
            if(iteration==7)return false;
        }
        mean=Jet<N>(m);square=Jet<N>(v);
        const auto f=equations(pc,m,v);const double det=f.em*f.ov-f.ev*f.om;
        if(!(std::abs(det)>1e-300) || !std::isfinite(det))return false;
        for(int k=0;k<N;++k) {
            std::array<double,7> derivative{};for(int j=0;j<7;++j)derivative[j]=p[j].dp[k];
            const auto rhs=equations(derivative,m,v);
            mean.dp[k]=(f.ev*rhs.o-f.ov*rhs.e)/det;
            square.dp[k]=(f.om*rhs.e-f.em*rhs.o)/det;
            if(!std::isfinite(mean.dp[k]) || !std::isfinite(square.dp[k]))return false;
        }
        const Jet<N> constant=mean*mean-square,two_m=Jet<N>(2)*mean;
        quotient[4]=p[6];quotient[3]=p[5]+two_m*quotient[4];
        for(int j=2;j>=0;--j)quotient[j]=p[j+2]+two_m*quotient[j+1]-constant*quotient[j+2];
        valid=true;return true;
    }
};
// A frozen rotation of the half-angle chart, applied identically to
// values and every RHS. Centering the chart on the arc avoids an artificial
// rational boundary layer near the global half-angle chart's pole.
inline int binomial(int n,int k){int x=1;for(int j=1;j<=k;++j)x=x*(n-j+1)/j;return x;}
template<int N> std::array<Jet<N>,7> rotate(const std::array<Jet<N>,7>& p,double angle) {
    const double kappa=std::tan(angle*.5),factor=1+kappa*kappa,normal=1/(factor*factor*factor);
    std::array<double,7> power{};power[0]=1;for(int j=1;j<7;++j)power[j]=power[j-1]*kappa;
    std::array<Jet<N>,7> out{};
    for(int i=0;i<7;++i)for(int j=0;j<7;++j) {
        double weight=0;
        for(int a=std::max(0,i-(6-j));a<=std::min(i,j);++a)
            weight+=binomial(j,a)*binomial(6-j,i-a)*power[j-a]*power[i-a]*((i-a)%2?-1:1);
        weight*=normal;out[i].value+=weight*p[j].value;
        for(int k=0;k<N;++k)out[i].dp[k]+=weight*p[j].dp[k];
    }
    return out;
}
// Direct Fourier construction of the same sextic. Avoid multiplying
// polynomials made mostly of constant zeroes while carrying eight RHS.
// The original generic builder remains the independent primal reference.
template<class T> std::array<T,7> spectrum_coefficients(T R,
        const std::array<coefficient_detail::C<T>,3>& lenses,
        const std::array<T,3>& masses,coefficient_detail::C<T> source,T rho) {
    using C=coefficient_detail::C<T>;using coefficient_detail::conj;
    const T R2=R*R,R3=R2*R;const C l1=conj(lenses[1]),l2=conj(lenses[2]);
    const std::array<C,3> d{C{R3},C{}-C{R2}*(l1+l2),C{R}*l1*l2};
    const std::array<C,4> n{C{}-source*d[0],
        C{R}*d[0]-source*d[1]-C{R2*(masses[0]+masses[1]+masses[2])},
        C{R}*d[1]-source*d[2]+C{R}*(C{masses[0]+masses[2]}*l1+C{masses[0]+masses[1]}*l2),
        C{R}*d[2]-C{masses[0]}*l1*l2};
    auto norm=[](C z){return z.re*z.re+z.im*z.im;};
    const T rho2=rho*rho,h0=rho2*(norm(d[0])+norm(d[1])+norm(d[2]))-(norm(n[0])+norm(n[1])+norm(n[2])+norm(n[3]));
    const C h1=C{rho2}*(d[1]*conj(d[0])+d[2]*conj(d[1]))
        -(n[1]*conj(n[0])+n[2]*conj(n[1])+n[3]*conj(n[2]));
    const C h2=C{rho2}*d[2]*conj(d[0])-(n[2]*conj(n[0])+n[3]*conj(n[1]));
    const C h3=C{}-n[3]*conj(n[0]);
    return {h0+T(2)*(h1.re+h2.re+h3.re),-T(4)*h1.im-T(8)*h2.im-T(12)*h3.im,
        T(3)*h0+T(2)*(h1.re-T(5)*h2.re-T(15)*h3.re),-T(8)*h1.im+T(40)*h3.im,
        T(3)*h0+T(2)*(-h1.re-T(5)*h2.re+T(15)*h3.re),-T(4)*h1.im+T(8)*h2.im-T(12)*h3.im,
        h0+T(2)*(-h1.re+h2.re-h3.re)};
}
template<int N> struct Coefficients {
    static_assert(N==0 || N==8,"triple root-pair jet dimension");
    using J=Jet<N>;using C=coefficient_detail::C<J>;
    J R,rho,lx1,lx2,ly2;std::array<J,7> coefficients{};
    Coefficients()=default;
    Coefficients(double radius,const Geometry& p,const std::array<double,N>& motion) {
        R=J(radius);rho=J(p.rho);lx1=J(p.a);lx2=J(p.bx);ly2=J(p.by);
        J X(p.X),Y(p.Y),m1(p.m1),m2(p.m2);
        if constexpr(N==8){X.dp[0]=1;Y.dp[1]=1;rho.dp[2]=1;m1.dp[3]=1;m2.dp[4]=1;lx1.dp[5]=1;lx2.dp[6]=1;ly2.dp[7]=1;R.dp=motion;}
        const std::array<C,3> lenses{C{},C{lx1},C{lx2,ly2}};
        coefficients=spectrum_coefficients(R,lenses,std::array<J,3>{J(1)-m1-m2,m1,m2},C{X,Y},rho);
    }
};
template<int N> struct Arc {
    using J=Jet<N>;using C=coefficient_detail::C<J>;
    Pair<N> pair;J R,rho,lx1,ly1,lx2,ly2;double center=0;std::array<std::array<J,3>,2> poles{};bool reciprocal=false;
    bool initialize(double radius,const Geometry& p,double lo,double hi,const std::array<double,N>& motion={},std::optional<Coefficients<N>>* cache=nullptr) {
        const double pi=std::acos(-1.),mid=(lo+hi)*.5,width=hi-lo;
        if(!(width>0 && width<1.9*pi))return false;
        reciprocal=std::abs(std::remainder(mid,2*pi))>pi*.5;
        const double base=reciprocal?pi:0,turn=2*pi*std::round((mid-base)/(2*pi));
        center=mid;
        const double l=lo-center,h=hi-center;
        if(!(l>-pi+.01 && h<pi-.01))return false;
        const double tl=std::tan(l*.5),th=std::tan(h*.5);
        if(!(th>tl) || std::max(std::abs(tl),std::abs(th))>16)return false;
        Coefficients<N> local;
        const Coefficients<N>* data=nullptr;
        if(cache){if(!*cache)cache->emplace(radius,p,motion);data=&**cache;}
        else {local=Coefficients<N>(radius,p,motion);data=&local;}
        R=data->R;rho=data->rho;
        const double co=std::cos(center),si=std::sin(center);
        lx1=J(co)*data->lx1;ly1=J(-si)*data->lx1;
        lx2=J(co)*data->lx2+J(si)*data->ly2;ly2=J(co)*data->ly2-J(si)*data->lx2;
        auto pc=data->coefficients;
        if(reciprocal)for(int j=0;j<7;++j)pc[j]=(j%2?J(-1):J(1))*data->coefficients[6-j];
        pc=rotate(pc,mid-base-turn);
        if(!pair.initialize(pc,tl,th))return false;
        const auto make_pole=[&](J lx,J ly) {
            const J minus=R-lx,plus=R+lx;
            std::array<J,3> q{minus*minus+ly*ly,J(-4)*R*ly,plus*plus+ly*ly};
            return q;
        };
        poles={make_pole(lx1,ly1),make_pole(lx2,ly2)};
        return true;
    }
    // Density with the known sqrt(1-x*x) factor removed. Neither value
    // nor parameter numerator is evaluated by subtracting two root values.
    bool density(double x,J& out) const {
        const double v=pair.square.value,h=std::sqrt(v),t=pair.mean.value+h*x,t2=t*t,one=1+t2;
        const auto& q=pair.quotient;
        double Q=q[4].value;for(int j=3;j>=0;--j)Q=Q*t+q[j].value;
        const double Qt=((4*q[4].value*t+3*q[3].value)*t+2*q[2].value)*t+q[1].value;
        std::array<double,2> pole{},pole_t{};
        for(int j=0;j<2;++j){const auto& a=poles[j];pole[j]=(a[2].value*t+a[1].value)*t+a[0].value;pole_t[j]=2*a[2].value*t+a[1].value;}
        const double ratio=-Q/(one*one*one*pole[0]*pole[1]);
        if(!(ratio>0) || !std::isfinite(ratio))return false;
        const double K=2/rho.value*std::sqrt(ratio),invQ=1/Q,invOne=1/one,invRho=1/rho.value;
        const std::array<double,2> invPole{1/pole[0],1/pole[1]};
        out.value=K*v;
        // Carry v*dt, not dt: this avoids dividing a tangent by the
        // vanishing root separation before multiplying by v again.
        for(int k=0;k<N;++k) {
            const double dv=pair.square.dp[k],vdt=v*pair.mean.dp[k]+.5*h*x*dv;
            double qp=q[4].dp[k];for(int j=3;j>=0;--j)qp=qp*t+q[j].dp[k];
            double denominator=6*t*vdt*invOne;
            for(int j=0;j<2;++j){const auto& a=poles[j];const double pp=(a[2].dp[k]*t+a[1].dp[k])*t+a[0].dp[k];denominator+=(v*pp+pole_t[j]*vdt)*invPole[j];}
            out.dp[k]=K*(dv-v*rho.dp[k]*invRho+.5*((v*qp+Qt*vdt)*invQ-denominator));
            if(!std::isfinite(out.dp[k]))return false;
        }
        return std::isfinite(out.value);
    }
};
} // namespace lcbinint::algebraic_boundary::triple::root_pair_detail
