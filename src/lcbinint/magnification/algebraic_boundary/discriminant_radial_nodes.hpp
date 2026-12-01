#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <vector>

namespace lcbinint::algebraic_boundary::discriminant_radial {
constexpr double half_pi=1.57079632679489661923;
constexpr int degree=12;
using Coefficients=std::array<double,degree+2>;

// Chebyshev interpolation of dσ/dθ on a small θ interval.
// The distance to the nearest projected singularity selects interval size.
struct CdfPiece {
    double left,right,offset,end;
    Coefficients density{},integral{};
};
inline const auto& cosines() {
    static const auto table=[]{
        std::array<Coefficients,degree+1> c{};
        for(int j=0;j<=degree;++j)
            for(int k=0;k<=degree;++k)c[j][k]=std::cos(2*half_pi*j*k/degree);
        return c;
    }();
    return table;
}
inline double eval(const Coefficients& c,double x) {
    double b=0,d=0;
    for(int k=degree+1;k>=1;--k) {
        const double prev=b;b=c[k]+2*x*b-d;d=prev;
    }
    return c[0]+x*b-d;
}

// x,w are Gauss-Legendre points/weights on [-1,1] in any ordering.
// Returns the corresponding physical R and physical dR weight. The
// deformation chooses spatial quadrature points for an already derived
// material derivative density; the chart does not differentiate the hints.
inline bool nodes(double a,double b,const std::vector<std::complex<double>>& roots,
    const double* x,const double* w,int n,double* radius,double* weight) {
    if(!(a>0 && b>a && std::isfinite(b)) || n<=0 || roots.empty())return false;
    std::vector<std::complex<double>> projected;
    for(auto z:roots) {
        if(!(z.real()>a && z.real()<b && z.imag()>0 && std::isfinite(z.imag())))return false;
        projected.push_back(std::asin(std::sqrt((z-a)/(b-a))));
    }
    const auto& cos=cosines();
    auto density=[&](double r) {
        double sum=0;
        for(auto z:roots) {
            const double d=r-z.real();sum+=1/std::sqrt(d*d+z.imag()*z.imag());
        }
        return sum;
    };
    std::vector<CdfPiece> pieces;
    pieces.reserve(32);
    std::vector<double> boundaries{half_pi};
    double left=0,total=0;
    while(!boundaries.empty()){
        const double right=boundaries.back(),half=.5*(right-left),mid=left+half;
        double distance=half_pi;
        for(auto z:projected)distance=std::min(distance,std::abs(z-mid));
        if(!(half>0) || boundaries.size()+pieces.size()>256)return false;
        if(half>.6*distance) {
            boundaries.push_back(mid);
            continue;
        }
        boundaries.pop_back();
        CdfPiece p{left,right,total,total};
        for(int j=0;j<=degree;++j) {
            const double sine=std::sin(mid+half*cos[j][1]);
            double val=density(a+(b-a)*sine*sine)*(2./degree);
            if(j==0 || j==degree)val*=.5;
            for(int k=0;k<=degree;++k)p.density[k]+=val*cos[j][k];
        }
        p.density[0]*=.5;p.density[degree]*=.5;
        p.integral[1]=p.density[0];
        p.integral[2]=.25*p.density[1];
        for(int k=2;k<=degree;++k){
            p.integral[k+1]+=.5*p.density[k]/(k+1);
            p.integral[k-1]-=.5*p.density[k]/(k-1);
        }
        p.integral[0]=-eval(p.integral,-1);
        total+=half*eval(p.integral,1);
        if(!(total>p.offset && std::isfinite(total)))return false;
        p.end=total;pieces.push_back(p);left=right;
    }
    for(int i=0;i<n;++i) {
        const double target=.5*total*(1+x[i]);
        auto it=std::lower_bound(pieces.begin(),pieces.end(),target,
            [](const CdfPiece& p,double v){return p.end<v;});
        if(it==pieces.end())return false;
        const double half=.5*(it->right-it->left),scaled=(target-it->offset)/half;
        double t=2*(target-it->offset)/(it->end-it->offset)-1;
        double lo=-1,hi=1;
        bool converged=false;
        for(int iter=0;iter<12;++iter) {
            const double res=eval(it->integral,t)-scaled;
            const double step=res/eval(it->density,t);
            if(!std::isfinite(step))return false;
            if(std::fabs(step)<2e-14){converged=true;break;}
            if(res>0)hi=t;else lo=t;
            t-=step;if(!(lo<t && t<hi))t=.5*(lo+hi);
        }
        if(!converged)return false;
        const double angle=it->left+half*(1+t),sine=std::sin(angle),cs=std::cos(angle);
        const double r=a+(b-a)*sine*sine;
        radius[i]=r;
        weight[i]=w[i]*total*(b-a)*sine*cs/density(r);
        if(!(r>a && r<b && weight[i]>0 && std::isfinite(weight[i])))return false;
    }
    return true;
}
}
