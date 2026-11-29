#pragma once
#include "coefficient_ball.hpp"
#include "geometry.hpp"
namespace lcbinint::algebraic_boundary::triple::rational_angular_detail {
using B=coefficient_ball_detail::Ball<double>;
using C=coefficient_detail::C<B>;
struct Radius {
    BoundaryT<B> boundary;
    std::array<C,4> fourier{};
    Radius(double R,const Geometry& p):boundary(boundary_from_radius(B(R),p)) {
        for(int k=0;k<4;++k) {
            for(int j=0;j+k<3;++j)fourier[k]=fourier[k]+C{B(p.rho)*B(p.rho)}*boundary.denominator[j+k]*coefficient_detail::conj(boundary.denominator[j]);
            for(int j=0;j+k<4;++j)fourier[k]=fourier[k]-boundary.numerator[j+k]*coefficient_detail::conj(boundary.numerator[j]);
        }
    }
};
struct Arc {
    std::array<double,5> q{};
    std::array<std::complex<double>,3> d{};
    double h=0,scale=0,model_error=INFINITY;
    bool ready=false;
    static B trig(double v){return B(v,16*std::numeric_limits<double>::epsilon());}
    bool prepare(const Radius& r,double R,const Geometry& p,double lo,double hi,double relative) {
        const double width=hi-lo,mid=lo+width*.5;
        if(!(width>.1 && width<3.0 && relative>0))return false;
        h=std::tan(width*.25);if(!(h>0 && h<1))return false;
        // A wider trig envelope includes the libm and argument-rounding floor.
        const B hb(h,32*std::numeric_limits<double>::epsilon()*(1+h));
        static constexpr int re[4][7]={{1,0,3,0,3,0,1},{1,0,1,0,-1,0,-1},{1,0,-5,0,-5,0,1},{1,0,-15,0,15,0,-1}};
        static constexpr int im[4][7]={{0,0,0,0,0,0,0},{0,2,0,4,0,2,0},{0,4,0,0,0,-4,0},{0,6,0,-20,0,6,0}};
        std::array<B,7> power{};
        for(int k=0;k<4;++k) {
            const C z=k?r.fourier[k]*C{trig(std::cos(k*mid)),trig(std::sin(k*mid))}:r.fourier[0];
            for(int j=0;j<7;++j)power[j]=power[j]+B(k?2:1)*(z.re*B(re[k][j])-z.im*B(im[k][j]));
        }
        std::array<B,5> quotient{};
        for(int k=6;k>=2;--k){quotient[k-2]=-power[k];power[k-2]=power[k-2]-hb*hb*quotient[k-2];}
        double qerr=0,hpower=1;
        for(int k=0;k<5;++k){q[k]=quotient[k].value;qerr+=quotient[k].error*hpower;hpower*=h;}
        // Enclose the central quotient on the complete arc, not just nodes.
        using I=interval_detail::Interval<double>;double qmin=INFINITY;
        for(int cell=0;cell<8;++cell) {
            I t(interval_detail::down(-h+2*h*cell/8),interval_detail::up(-h+2*h*(cell+1)/8));
            I value(q[4]);for(int k=3;k>=0;--k)value=value*t+I(q[k]);qmin=std::min(qmin,value.lo);
        }
        if(!(qmin>0))return false;
        // |D(u)|=R*|R*u-a|*|R*u-b|. Distance to each lens is
        // minimized either at its polar angle or at a physical arc endpoint.
        double dmin=R;
        for(auto lens:{Complex(p.a,0),Complex(p.bx,p.by)}) {
            const double a=std::arg(lens),rad=std::abs(lens),pi=std::acos(-1.);
            const double delta=std::remainder(a-mid,2*pi);
            double gap=std::abs(R-rad);
            if(std::abs(delta)>width*.5) {
                const double edge=mid+std::copysign(width*.5,delta);
                gap=std::abs(R*Complex(std::cos(edge),std::sin(edge))-lens);
            }
            // Allow distance evaluation and arc endpoint rounding.
            gap=std::max(0.,gap-128*std::numeric_limits<double>::epsilon()*(1+R+rad));dmin*=gap;
        }
        const double residual=std::abs(power[0].value)+power[0].error+h*(std::abs(power[1].value)+power[1].error)+h*h*qerr;
        const double denmin=p.rho*dmin;
        model_error=4*std::acos(-1.)*R*residual/(std::sqrt(qmin)*denmin);
        if(!std::isfinite(model_error) || model_error>relative*R*width*.1)return false;
        for(int k=0;k<3;++k) {
            const auto v=r.boundary.denominator[k];
            d[k]=Complex(v.re.value,v.im.value)*std::polar(1.,k*mid);
        }
        scale=2*R*h*h/p.rho;ready=true;return true;
    }
    bool sample(double x,double& value,double& error)const {
        const double t=h*x;double num=q[4],sum=std::abs(q[4]);
        for(int k=3;k>=0;--k){num=num*t+q[k];sum=sum*std::abs(t)+std::abs(q[k]);}
        const Complex a(1,-t),b(1,t),g=d[0]*a*a+d[1]*a*b+d[2]*b*b;
        const double den=std::norm(g),shape=1+t*t;
        if(!(num>0 && den>0) || !std::isfinite(den))return false;
        value=scale*std::sqrt(num/den)/(shape*std::sqrt(shape));
        const double condition=(std::abs(d[0])+std::abs(d[1])+std::abs(d[2]))*shape/std::abs(g);
        error=std::abs(value)*256*std::numeric_limits<double>::epsilon()*(1+sum/num+condition);
        return std::isfinite(value) && std::isfinite(error);
    }
};
}
