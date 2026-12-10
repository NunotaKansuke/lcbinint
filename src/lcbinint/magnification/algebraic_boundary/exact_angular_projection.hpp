#pragma once

#include "lcbinint/magnification/algebraic_boundary/exact_radial_support.hpp"
#include <optional>

namespace lcbinint::ray_experiment::projection {
namespace exact_angular_detail {
namespace support = algebraic_boundary::exact_support_detail;
using Z = support::Integer;
using Poly = std::array<Z,17>;

// z = r*(1+i*t), with signed r. S clears all input denominators.
// The discriminant of the sextic after multiplication by |D|^2 has
// the known factor (1+t*t)^7; the remaining homogeneous form has degree 16.
inline Z sample(const std::array<Z,5>& p,const Z& S,int t) {
    const auto& [a,m,X,Y,rho] = p;
    const int n=1+t*t;
    const Z s2=S*S;
    const Z nr[]{m*a, X*a-s2+Y*a*t, -S*(X*(1-t*t)+2*t*Y+a*n), n*s2};
    const Z ni[]{0, Y*a-(X*a-s2)*t, -S*(Y*(1-t*t)-2*t*X), -t*n*s2};
    const Z dr[]{0,-rho*a,rho*S*(1-t*t)};
    const Z di[]{0,rho*a*t,-2*t*rho*S};
    std::array<Z,7> c{};
    for(int j=0;j<4;++j)for(int k=0;k<4;++k)c[j+k]+=nr[j]*nr[k]+ni[j]*ni[k];
    for(int j=0;j<3;++j)for(int k=0;k<3;++k)c[j+k]-=dr[j]*dr[k]+di[j]*di[k];
    // Clearing all input denominators commonly gives the sextic a large
    // dyadic content. Remove it before elimination and restore Disc's
    // homogeneous degree ten afterward.
    unsigned shift=std::numeric_limits<unsigned>::max();
    for(const auto& x:c)if(x!=0)shift=std::min(shift,static_cast<unsigned>(boost::multiprecision::lsb(x<0?-x:x)));
    if(shift)for(auto& x:c)x>>=shift;
    // In the last row and column of Bezout(P,P'), the five off-diagonal
    // entries are c6*v[i] and the diagonal entry is 6*c6^2.
    std::array<std::array<Z,6>,6> b{};
    for(int i=1;i<=6;++i)for(int j=0;j<i;++j) {
        Z w=c[i]*(j+1)*c[j+1];
        if(i<6)w-=c[j]*(i+1)*c[i+1];
        for(int k=0;k<i-j;++k)b[i-1-k][j+k]+=w;
    }
    // Factor c6 from both margins. The Schur complement at the constant
    // pivot 6 gives Disc(P) = det(6*B5 - v*v^T) / 6^4.
    std::array<Z,5> v;
    for(int i=0;i<5;++i)v[i]=(i+1)*c[i+1];
    for(int i=0;i<5;++i)for(int j=i;j<5;++j) {
        b[i][j]=6*b[i][j]-v[i]*v[j];
        if(i!=j)b[j][i]=b[i][j];
    }
    std::array<Z,32> minor;
    minor[0]=1;
    for(unsigned columns=1;columns<32;++columns) {
        const int row=__builtin_popcount(columns)-1;
        int term_sign=(row&1)?-1:1;
        for(unsigned bits=columns;bits;bits&=bits-1) {
            const int col=__builtin_ctz(bits);
            const auto sub=columns^(1u<<col);
            if(term_sign>0)minor[columns]+=minor[sub]*b[row][col];
            else minor[columns]-=minor[sub]*b[row][col];
            term_sign=-term_sign;
        }
    }
    Z det=std::move(minor[31]);
    Z divisor=1296; // 6^4
    for(int j=0;j<7;++j)divisor*=n;
    return (det << (10*shift))/divisor;
}

inline Poly polynomial(const std::array<double,5>& inputs) {
    std::array<support::Dyadic,5> dyadics;
    int exponent=0;
    for(int j=0;j<5;++j) {
        dyadics[j]=support::Dyadic(inputs[j]);
        exponent=std::min(exponent,dyadics[j].e);
    }
    const Z S=Z(1)<<(-exponent);
    std::array<Z,5> p;
    for(int j=0;j<5;++j)p[j]=dyadics[j].n<<(dyadics[j].e-exponent);
    Poly differences{}, power{}, basis{};
    for(int j=0;j<=16;++j)differences[j]=sample(p,S,j-8);
    constexpr long long factorial=20922789888000LL; // 16!
    long long multiplier=factorial;
    basis[0]=1;
    for(int j=0;j<=16;++j) {
        for(int k=0;k<=j;++k)power[k]+=differences[0]*multiplier*basis[k];
        if(j==16)break;
        for(int k=0;k<16-j;++k)differences[k]=differences[k+1]-differences[k];
        for(int k=j+1;k>=1;--k)basis[k]=basis[k-1]-(j-8)*basis[k];
        basis[0]*=8-j;
        multiplier/=j+1;
    }
    return power;
}

inline int choose(int n,int k) {
    int v=1;
    for(int i=1;i<=k;++i)v=v*(n+1-i)/i;
    return v;
}

// Transform from t in [-1,1] to the degree-16 Bernstein basis. The
// common factor 16! makes every coefficient integral.
inline support::BernsteinBox<16> box(const Poly& power) {
    Poly translated{};
    for(int j=0;j<=16;++j)for(int k=j;k<=16;++k) {
        const int coefficient=((k-j)%2?-1:1)*choose(k,j);
        translated[j]+=(power[k]*coefficient)<<j;
    }
    support::BernsteinBox<16> out;
    out.lo=-1;out.hi=1;
    for(int i=0;i<=16;++i)for(int j=0;j<=i;++j)
        out.b[i]+=translated[j]*(20922789888000LL/choose(16,j))*choose(i,j);
    return out;
}

inline int sign_at(const Poly& power,double t) {
    const support::Dyadic x(t);
    if(!x.n)return boost::multiprecision::sign(power[0]);
    // The two slope charts use |t| <= 1. Clear the powers of the dyadic
    // denominator during Horner evaluation so the sign is exact.
    Z value=power[16];
    for(int j=15;j>=0;--j)value=value*x.n+(power[j]<<((-x.e)*(16-j)));
    return boost::multiprecision::sign(value);
}

// A box with exactly one sign variation has an isolated simple root.
// Estimate it in the local Bernstein coordinates, where tiny root gaps
// do not suffer cancellation from changing back to projective monomials.
inline double estimate_bearing(const support::BernsteinBox<16>& box) {
    std::array<long double,17> coefficients{};
    for(int j=0;j<=16;++j) {
        coefficients[j]=box.b[j].convert_to<long double>()*choose(16,j);
        if(!std::isfinite(coefficients[j]))return std::numeric_limits<double>::quiet_NaN();
    }
    double left=0,right=1;
    const bool positive=coefficients[0]>0;
    for(int j=0;j<52;++j) {
        const double t=(left+right)*.5;
        // Factor out the positive weight of the nearest endpoint. Both
        // Horner arguments are <= 1 even when t is next to an endpoint.
        const bool reverse=t>.5;
        const long double r=reverse?(1-t)/t:t/(1-t);
        long double h=coefficients[reverse?0:16];
        for(int k=1;k<=16;++k)h=h*r+coefficients[reverse?k:16-k];
        if((h>0)==positive)left=t;else right=t;
    }
    return box.lo+(box.hi-box.lo)*((left+right)*.5);
}

inline bool refine_bearing(const Poly& power,const support::BernsteinBox<16>& box,
                           double& lo,double& hi) {
    if(lo==hi)return true;
    const int left=boost::multiprecision::sign(box.b[0]);
    const int right=boost::multiprecision::sign(box.b[16]);
    if(!left || !right || left==right)return false;
    if(hi-lo<=4.e-14)return true;
    const double candidate=estimate_bearing(box);
    if(std::isfinite(candidate)) {
        const double trial_lo=std::max(lo,candidate-1.5e-14);
        const double trial_hi=std::min(hi,candidate+1.5e-14);
        const int l=sign_at(power,trial_lo),r=sign_at(power,trial_hi);
        if(!l){lo=hi=trial_lo;return true;}
        if(!r){lo=hi=trial_hi;return true;}
        if(l==left && r==right){lo=trial_lo;hi=trial_hi;return true;}
    }
    while(hi-lo>4.e-14) {
        const double mid=(lo+hi)*.5;
        const int sign=sign_at(power,mid);
        if(!sign){lo=hi=mid;break;}
        if(sign==left)lo=mid;else hi=mid;
    }
    return true;
}
} // namespace exact_angular_detail

// A witness in each gap between consecutive distinct discriminant directions.
// Positive-radius counts at these angles distinguish the physical contacts.
// This includes the chart seams and both signs of r. Repeated roots that
// cannot be isolated, or a gap that collapses in double, fail closed.
inline std::optional<std::vector<double>> exact_angular_witnesses(
    double a,double m,double X,double Y,double rho,std::vector<double>* bearings=nullptr) {
    using namespace exact_angular_detail;
    if(bearings)bearings->clear();
    std::array<double,5> inputs{a,m,X,Y,rho};
    if(!(a>0 && m>0 && m<1 && rho>0) ||
       !std::all_of(inputs.begin(),inputs.end(),[](double v){return std::isfinite(v);}))
        return std::nullopt;
    auto power=polynomial(inputs);
    constexpr double pi=3.14159265358979323846;
    std::vector<std::pair<double,double>> arcs;
    for(int chart=0;chart<2;++chart) {
        if(chart) {
            std::reverse(power.begin(),power.end());
            for(int j=1;j<16;j+=2)power[j]=-power[j];
        }
        auto isolated=support::isolate_bernstein(box(power));
        if(!isolated.completed)return std::nullopt;
        for(const auto& b:isolated.boxes) {
            if(b.lo==1 && b.hi==1)continue; // next chart owns the seam
            auto lo=b.lo,hi=b.hi;
            if(bearings && !refine_bearing(power,b,lo,hi))return std::nullopt;
            arcs.emplace_back(std::atan(lo)+chart*(pi/2),std::atan(hi)+chart*(pi/2));
        }
    }
    if(arcs.empty())return std::vector<double>{0.};
    std::vector<double> witness;
    for(size_t i=0;i<arcs.size();++i) {
        const double lo=arcs[i].second;
        const double hi=i+1<arcs.size()?arcs[i+1].first:arcs.front().first+pi;
        if(!(hi-lo>64*std::numeric_limits<double>::epsilon()))return std::nullopt;
        double mid=(lo+hi)*.5;
        if(mid<0)mid+=pi;
        if(mid>=pi)mid-=pi;
        witness.push_back(mid);
        witness.push_back(mid+pi);
    }
    std::sort(witness.begin(),witness.end());
    if(bearings) {
        for(const auto& [lo,hi]:arcs) {
            double t=.5*(lo+hi);
            if(t<0)t+=pi;
            bearings->push_back(t);
            bearings->push_back(t+pi);
        }
        std::sort(bearings->begin(),bearings->end());
    }
    return witness;
}
} // namespace lcbinint::ray_experiment::projection
