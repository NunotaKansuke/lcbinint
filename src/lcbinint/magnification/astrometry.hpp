#pragma once
#include "algebraic_boundary/fp_env.hpp"
#include "angular_extension.hpp"
#include <algorithm>
#include <limits>
#include <boost/math/quadrature/gauss_kronrod.hpp>
#include <boost/math/quadrature/gauss.hpp>
#include <array>
#include <cmath>
#include <complex>
#include <stdexcept>

namespace lcbinint::astrometry {
using Z=std::complex<double>;
constexpr double pi=3.14159265358979323846;

// Rows hold normalized flux and the two uncentred first moments. The
// remaining triples are derivatives in the same order as the input vector.
template<int N> struct Packet {
    std::array<double,3*(N+1)> v{},error{};
    double& operator[](int i){return v[i];}
    void add(const Packet& b,double w=1.) {
        for(size_t i=0;i<v.size();++i) {
            v[i]+=w*b.v[i];
            error[i]+=std::abs(w)*b.error[i];
        }
    }
    void set(int row,double flux,Z moment) {
        v[3*row]=flux;v[3*row+1]=moment.real();v[3*row+2]=moment.imag();
    }
    Z moment(int row) const {return {v[3*row+1],v[3*row+2]};}
};

enum class Method { point, disk, angular };

struct Work {
    int nodes=0;
    bool regular=true;
    Method method=Method::point;
    void count(int n=1) {
        if((nodes+=n)>500000)throw std::runtime_error("astrometric quadrature budget exhausted");
    }
};

// Evaluate flux, moment and tangent together. An outer panel inherits
// radial/angular errors from its inner rule with positive weights.
template<int N,class Function>
Packet<N> integrate(Function&& f,double tol,Work& work,double a=0.,double b=pi,int depth=0) {
    // Triple tangents benefit from a single ordered sweep through all
    // continued arcs. Other packets can extend K15 in place to 31 nodes.
    constexpr int order=N==8?10:7;
    using K=boost::math::quadrature::gauss_kronrod<double,2*order+1>;
    using G=boost::math::quadrature::gauss<double,order>;
    const double mid=.5*(a+b),half=.5*(b-a);
    using E=ray_experiment::ExtendedAngularRule;
    Packet<N> hi,lo,ext;
    for(int i=-order;i<=order;++i) {
        work.count();
        const int j=std::abs(i);
        const auto value=f(mid+half*(i<0?-1.:1.)*K::abscissa()[j]);
        hi.add(value,half*K::weights()[j]);
        if constexpr(order==7)for(size_t k=0;k<hi.v.size();++k)ext[k]+=half*E::weights[2*j]*value.v[k];
        if((order+j)%2==1)lo.add(value,half*G::weights()[j/2]);
    }
    bool split=false;
    ext.error=hi.error;
    for(size_t i=0;i<hi.v.size();++i) {
        const double defect=std::abs(hi.v[i]-lo.v[i]);
        if(!std::isfinite(defect))throw std::runtime_error("nonfinite astrometric integrand");
        hi.error[i]+=2*defect;
        if(defect>tol*(.01+half+std::abs(hi.v[i])))split=true;
    }
    if(!split || depth==12)return hi;
    if(order==7 && depth<3) {
        for(double& e:ext.error)e*=E::inherited_bound;
        for(int i=-15;i<=15;i+=2) {
            work.count();
            const int j=std::abs(i);
            ext.add(f(mid+half*(i<0?-1.:1.)*E::nodes[j]),half*E::weights[j]);
        }
        split=false;
        for(size_t k=0;k<hi.v.size();++k) {
            const double defect=std::abs(hi[k]-ext[k]);
            if(!std::isfinite(defect))throw std::runtime_error("nonfinite astrometric extension");
            ext.error[k]+=2*defect;
            if(defect>tol*(.01+half+std::abs(ext[k])))split=true;
        }
        if(!split)return ext;
    }
    auto result=integrate<N>(f,tol,work,a,mid,depth+1);
    result.add(integrate<N>(f,tol,work,mid,b,depth+1));
    return result;
}

// Keep the moment in the local lens frame until the quotient is formed.
template<int N> void normalize(Packet<N>& p) {
    const double mu=p[0];
    if(!(mu>0.) || !std::isfinite(mu))throw std::runtime_error("invalid astrometric flux");
    const Z center=p.moment(0)/mu;
    p.set(0,mu,center);
    const double lower=std::max(mu-p.error[0],std::numeric_limits<double>::min());
    for(int k=1;k<=2;++k)p.error[k]=(p.error[k]+std::abs(p[k])*p.error[0])/lower;
    for(int j=1;j<=N;++j) {
        const int i=3*j;
        const double d=p[i];
        p.set(j,d,(p.moment(j)-center*d)/mu);
        for(int k=1;k<=2;++k)
            p.error[i+k]=(p.error[i+k]+std::abs(p[k])*p.error[i]+
                (std::abs(d)+p.error[i])*p.error[k]+std::abs(p[i+k])*p.error[0])/lower;
    }
}

template<int N,int L> Packet<N> evaluate(const double*,double,double,Work&,bool);
template<int N> Packet<N> binary_disk(const double*,double,double,Work&);
template<int N> Packet<N> triple_disk(const double*,double,double,Work&);
} // namespace lcbinint::astrometry
