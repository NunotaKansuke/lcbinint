#pragma once
#include "SkowronGould.h"
#include <array>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace lcbinint::ray_experiment::projection {

// A ray uses z=r*e with e=(1,t)/sqrt(1+t²) or its quarter turn.
// The sextic's discriminant, multiplied by (1+t²)^8, is a polynomial
// of degree at most 16 for a binary lens. Interpolate in two bounded
// slope charts. The candidates include tangencies on the opposite ray.
// Floating point roots are projection hints, not a coverage proof.
template<class T>
inline T discriminant(T t,bool rotated,T a,T m,T X,T Y,T rho) {
    const T scale=1/std::sqrt(static_cast<long double>(1+t*t));
    const T x=(rotated?-t:1)*scale,y=(rotated?1:t)*scale;
    // Normalize the direction in the working precision.
    const T refine=(3-(x*x+y*y))/2,ex=x*refine,ey=y*refine;
    const T e2x=ex*ex-ey*ey,e2y=2*ex*ey;
    const T nr[4]={m*a*e2x,a*(X*ex-Y*ey)-ex,-a*e2x-X,ex};
    const T ni[4]={m*a*e2y,a*(X*ey+Y*ex)-ey,-a*e2y-Y,ey};
    T p[7]{};
    for(int j=0;j<4;++j)for(int k=0;k<4;++k)p[j+k]+=nr[j]*nr[k]+ni[j]*ni[k];
    const T h=rho*rho;
    p[2]-=h*a*a;p[3]+=2*h*a*ex;p[4]-=h;
    // det Bezout(P,P') is proportional to Disc(P) for the monic P.
    T B[6][6]{};
    for(int i=1;i<=6;++i)for(int j=0;j<i;++j) {
        const T w=p[i]*(j+1)*p[j+1]-(i==6?0:p[j]*(i+1)*p[i+1]);
        for(int k=0;k<i-j;++k)B[i-1-k][j+k]+=w;
    }
    T det=1;
    auto mag=[](T v){return v<0?-v:v;};
    for(int k=0;k<6;++k) {
        int best=k;
        for(int i=k+1;i<6;++i)if(mag(B[i][k])>mag(B[best][k]))best=i;
        if(!B[best][k])return 0;
        if(best!=k){for(int j=k;j<6;++j)std::swap(B[best][j],B[k][j]);det=-det;}
        det*=B[k][k];
        for(int i=k+1;i<6;++i) {
            const T f=B[i][k]/B[k][k];
            for(int j=k+1;j<6;++j)B[i][j]-=f*B[k][j];
        }
    }
    T power=1+t*t;power*=power;power*=power;power*=power;
    return det*power;
}

template<class T>
inline std::vector<double> angular_candidates(double a,double m,double X,double Y,double rho) {
    constexpr int N=16;
    constexpr double pi=3.14159265358979323846;
    std::vector<double> angles;
    for(bool rotated:{false,true}) {
        // Exact dyadic slopes keep interpolation independent of tabulation
        // roundoff. Newton divided differences converted to monomials.
        std::array<T,N+1> dif{},poly{};
        for(int i=0;i<=N;++i)dif[i]=discriminant<T>(T(i-8)/8,rotated,a,m,X,Y,rho);
        for(int order=1;order<=N;++order)
            for(int i=N;i>=order;--i)dif[i]=(dif[i]-dif[i-1])*8/order;
        poly[0]=dif[N];
        for(int k=N-1;k>=0;--k) {
            const T x=T(k-8)/8;
            for(int i=N-k;i>=1;--i)poly[i]=poly[i-1]-x*poly[i];
            poly[0]=dif[k]-x*poly[0];
        }
        std::array<::complex,N+1> coefficients{},roots{};
        double norm=0;
        for(int i=0;i<=N;++i)norm=std::max(norm,std::abs(static_cast<double>(poly[i])));
        if(!(norm>0 && std::isfinite(norm)))continue;
        for(int i=0;i<=N;++i)coefficients[i].re=static_cast<double>(poly[i])/norm;
        int degree=N;
        while(degree && std::abs(coefficients[degree].re)<1e-18)--degree;
        if(!degree)continue;
        cmplx_roots_gen(roots.data(),coefficients.data(),degree,true,false);
        for(int i=0;i<degree;++i) {
            if(!std::isfinite(roots[i].re) || !std::isfinite(roots[i].im))continue;
            if(std::abs(roots[i].im)>1e-8 || std::abs(roots[i].re)>1+1e-10)continue;
            double angle=std::atan(roots[i].re)+(rotated?pi/2:0);
            if(angle<0)angle+=pi;
            angles.push_back(angle);angles.push_back(angle+pi);
        }
    }
    std::sort(angles.begin(),angles.end());
    angles.erase(std::unique(angles.begin(),angles.end(),[](double x,double y){
        return std::abs(x-y)<1e-12;
    }),angles.end());
    return angles;
}
}
