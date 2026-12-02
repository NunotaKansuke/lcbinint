#pragma once
#include "../geometry.hpp"
#include <algorithm>
#include <cstdint>
namespace lcbinint::algebraic_boundary::triple::angular_disk_detail {
// The exterior of a positive, distinct triple lens has four physical images.
// A continuous ray to infinity with no caustic transfers that count to y.
struct EscapeTest {
    const Geometry& g;Complex y,u;
    std::array<Complex,3> lens=g.lenses();
    std::array<double,3> mass=g.masses();
    int visits=0;
    bool excludes(Complex f,double bound)const{
        auto local=f*std::conj(u);
        return (local.real()<0?std::abs(f):std::abs(local.imag()))>bound;
    }
    bool clear(Complex z,double half,int depth){
        if(++visits>1200)return false;
        double R=1.415*half+4e-14*(1+std::abs(z));
        std::array<double,3>d{},upper{};int close=0;
        for(int j=0;j<3;j++){
            d[j]=std::abs(z-lens[j]);if(d[j]<d[close])close=j;
            double h=d[j]-R;upper[j]=h>0?mass[j]/(h*h):INFINITY;
        }
        double rest=upper[(close+1)%3]+upper[(close+2)%3];
        if(upper[close]+rest<1-1e-12 || mass[close]/std::pow(d[close]+R,2)>(1+rest)*1.000000000001)return true;
        if(std::isfinite(rest)){
            Complex f=z-y,shear{};double radius=R,ds=0,noise=1+std::abs(z)+std::abs(y);
            for(int j=0;j<3;j++){
                if(j==close && d[j]<=2*R){radius+=std::sqrt(mass[j]*(1+rest));continue;}
                double h=d[j]-R;
                auto inv=inverse_conjugate(z-lens[j]),term=mass[j]*inv;
                f-=term;shear+=term*inv;noise+=std::abs(term);
                radius+=std::abs(term)*(R/h);
                ds+=mass[j]/(d[j]*d[j])*(R/h)*(2+R/h);
            }
            if(excludes(f,radius*1.00000000001+1e-12*noise))return true;
            if(d[close]>2*R && std::abs(std::abs(shear)-1)>ds*1.00000000001+1e-12*(1+rest+upper[close]))return true;
        }
        if(depth>=22)return false;
        double h=.5*half;
        for(double x:{-h,h})for(double v:{-h,h})if(!clear(z+Complex(x,v),h,depth+1))return false;
        return true;
    }
    bool run(){
        if(!(mass[0]>0 && mass[1]>0 && mass[2]>0 && lens[0]!=lens[1] && lens[0]!=lens[2] && lens[1]!=lens[2]))return false;
        for(auto z:lens)if(!clear(z,1.00000000001+1e-13*std::abs(z),0))return false;
        return true;
    }
};

} // namespace lcbinint::algebraic_boundary::triple::angular_disk_detail
