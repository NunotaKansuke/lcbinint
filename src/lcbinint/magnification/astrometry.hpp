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

// The value row holds flux, x, y and optionally xx, xy, yy. Derivative
// rows follow in input order. D is fixed at compile time so the default
// kernel allocates and refines only first moments.
template<int N,int D=3> struct Packet {
    static_assert(D==3 || D==6);
    std::array<double,D*(N+1)> v{},error{};
    double& operator[](int i){return v[i];}
    void add(const Packet& b,double w=1.) {
        for(size_t i=0;i<v.size();++i) {
            v[i]+=w*b.v[i];
            error[i]+=std::abs(w)*b.error[i];
        }
    }
    void set(int row,double flux,Z moment) {
        v[D*row]=flux;v[D*row+1]=moment.real();v[D*row+2]=moment.imag();
    }
    Z moment(int row) const {return {v[D*row+1],v[D*row+2]};}
};

enum class Method { point, disk, angular };

// Owned by one batch. Retain only centre images and their inverse maps.
// Never reuse a magnification, moment or partial from a previous epoch.
struct ImageSeeds {
    int count=0;
    std::array<double,5> lens{};
    Z source{};
    Z image[10],shear[10];
    double inverse_det[10];
};

struct Work {
    int nodes=0;
    bool regular=true;
    Method method=Method::point;
    ImageSeeds* seeds=nullptr;
    void count(int n=1) {
        if((nodes+=n)>500000)throw std::runtime_error("astrometric quadrature budget exhausted");
    }
};

// Evaluate flux, moment and tangent together. An outer panel inherits
// radial/angular errors from its inner rule with positive weights.
template<int N,int D=3,class Function>
Packet<N,D> integrate(Function&& f,double tol,Work& work,double a=0.,double b=pi,int depth=0) {
    // Triple tangents benefit from a single ordered sweep through all
    // continued arcs. Other packets can extend K15 in place to 31 nodes.
    constexpr int order=N==8?10:7;
    using K=boost::math::quadrature::gauss_kronrod<double,2*order+1>;
    using G=boost::math::quadrature::gauss<double,order>;
    const double mid=.5*(a+b),half=.5*(b-a);
    using E=ray_experiment::ExtendedAngularRule;
    Packet<N,D> hi,lo,ext;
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
    auto result=integrate<N,D>(f,tol,work,a,mid,depth+1);
    result.add(integrate<N,D>(f,tol,work,mid,b,depth+1));
    return result;
}

// Keep the moment in the local lens frame until the quotient is formed.
template<bool Propagate=true,int N,int D> void normalize(Packet<N,D>& p) {
    const double mu=p[0];
    if(!(mu>0.) || !std::isfinite(mu))throw std::runtime_error("invalid astrometric flux");
    const Z center=p.moment(0)/mu;
    p.set(0,mu,center);
    const double lower=std::max(mu-p.error[0],std::numeric_limits<double>::min());
    if constexpr(Propagate)for(int k=1;k<=2;++k)p.error[k]=(p.error[k]+std::abs(p[k])*p.error[0])/lower;
    for(int j=1;j<=N;++j) {
        const int i=D*j;
        const double d=p[i];
        p.set(j,d,(p.moment(j)-center*d)/mu);
        if constexpr(Propagate)for(int k=1;k<=2;++k)
            p.error[i+k]=(p.error[i+k]+std::abs(p[k])*p.error[i]+
                (std::abs(d)+p.error[i])*p.error[k]+std::abs(p[i+k])*p.error[0])/lower;
    }
    if constexpr(D==6) {
        // Normalize the raw second moments before subtracting C_i C_j.
        // The error of a product includes the product of the two errors.
        auto product_error=[&](int a,int b) {
            return std::abs(p[a])*p.error[b]+(std::abs(p[b])+p.error[b])*p.error[a];
        };
        for(int k=3;k<6;++k) {
            const int a=k==5?2:1,b=k==3?1:2;
            const double raw=p[k]/mu;
            const double err=(p.error[k]+std::abs(raw)*p.error[0])/lower;
            for(int j=1;j<=N;++j) {
                const int i=D*j;
                const double derivative=(p[i+k]-raw*p[i])/mu;
                if constexpr(Propagate)p.error[i+k]=(p.error[i+k]+std::abs(raw)*p.error[i]+
                    (std::abs(p[i])+p.error[i])*err+std::abs(derivative)*p.error[0])/lower+
                    product_error(i+a,b)+product_error(a,i+b);
                p[i+k]=derivative-p[i+a]*p[b]-p[a]*p[i+b];
            }
            if constexpr(Propagate)p.error[k]=err+product_error(a,b);
            p[k]=raw-p[a]*p[b];
        }
    }
}

template<int N,int L,int D=3> Packet<N,D> evaluate(const double*,double,double,Work&,bool);
template<int N,int D=3> Packet<N,D> binary_disk(const double*,double,double,Work&);
template<int N> Packet<N> triple_disk(const double*,double,double,Work&);
} // namespace lcbinint::astrometry
