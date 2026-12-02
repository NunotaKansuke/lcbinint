#pragma once
#include "../geometry.hpp"
#include <algorithm>
#include <cstdint>
namespace lcbinint::algebraic_boundary::triple::angular_disk_detail {
// A critical point of a unit-mass lens is at most one Einstein radius
// from its nearest pole. Enclose the critical set over the source disk.
template<int groups> struct CriticalGrid {
    using Mask=uint64_t;
    static constexpr Mask full=~Mask(0) >> (64-groups);
    const Geometry& g;
    std::array<Complex,3> lens=g.lenses();
    std::array<double,3> mass=g.masses();
    int visits=0;
    int budget=groups==16?1024:1800,max_depth=groups==16?13:22;

    Mask blocked=0;
    std::array<Complex,groups> mid{};
    double arc_radius, arc_slack;
    void mark(Complex z,double half,int depth,Mask mask){
        mask&=~blocked;if(!mask)return;
        if(++visits>budget){blocked|=mask;return;}
        double R=1.415*half+2e-14*(1+std::abs(z)), upper=0;
        std::array<double,3> d{},bound{};
        int closest=0;
        for(int j=0;j<3;j++){
            d[j]=std::abs(z-lens[j]);
            if(d[j]<d[closest])closest=j;
            double gap=d[j]-R;
            bound[j]=gap>0?mass[j]/(gap*gap):INFINITY;
            upper+=bound[j];
        }
        if(upper<1-1e-12)return;
        double far=d[closest]+R;
        if(mass[closest]/(far*far)>1.000000000001*(1+bound[(closest+1)%3]+bound[(closest+2)%3]))return;
        // Even in a box containing a pole, its deflection is bounded
        // ON the critical curve: m/d^2 <= 1 + sum(other shear bounds).
        // This avoids subdividing to the tiny pole Einstein radius just
        // to exclude a distant or fully enclosed caustic from the limb.
        if(d[closest]<=2*R){
            double rest=bound[(closest+1)%3]+bound[(closest+2)%3];
            if(std::isfinite(rest)){
                Complex other=z-Complex(g.X,g.Y);
                double uncertainty=R+std::sqrt(mass[closest]*(1+rest)),scale=1+std::abs(z)+std::hypot(g.X,g.Y);
                for(int j=0;j<3;j++)if(j!=closest){
                    auto term=mass[j]*inverse_conjugate(z-lens[j]);other-=term;scale+=std::abs(term);
                    uncertainty+=mass[j]*R/(d[j]*(d[j]-R));
                }
                const double limit=1.00000000001*uncertainty+arc_radius+1e-12*scale;
                for(Mask bits=mask;bits;bits&=bits-1){
                    int j=__builtin_ctzll(bits);
                    if(std::abs(other-mid[j])>limit)mask&=~(Mask(1)<<j);
                }
                if(!mask)return;
            }
        }
        if(d[closest]>R){
            Complex f=z-Complex(g.X,g.Y),shear{};
            double ds=0,remainder=0,condition=1+std::abs(z)+std::hypot(g.X,g.Y),shear_condition=1;
            for(int j=0;j<3;j++){
                double gap=d[j]-R;
                auto inv=inverse_conjugate(z-lens[j]);auto term=mass[j]*inv;
                f-=term;shear+=term*inv;
                double base=mass[j]/(d[j]*d[j]);
                ds+=base*(R/gap)*(2+R/gap);
                remainder+=base*R*(R/gap);
                condition+=std::abs(term);shear_condition+=base;
            }
            const double mod=std::abs(shear);
            double noise=1e-12*(condition+R*shear_condition);
            if(std::abs(mod-1)>ds*1.000000000001+1e-12*shear_condition ||
               std::abs(f)>g.rho+R*(1+mod)+remainder+noise)return;
            if(mod>0){
                // Projection onto the short axis of the local Jacobian.
                // |Im(f exp(-i arg(shear)/2))| squared uses no atan2.
                auto axis=std::conj(std::sqrt(shear/mod));
                auto projection=std::imag(f*axis);
                if(std::abs(projection)>g.rho+R*std::abs(1-mod)+remainder+noise)return;
                double small=R*std::abs(1-mod)+remainder+noise+arc_slack;
                double big=R*(1+mod)+remainder+noise+arc_radius;
                for(Mask bits=mask;bits;bits&=bits-1){
                    int i=__builtin_ctzll(bits);
                    Complex delta=f-mid[i];
                    // Project the limb tangent too. At grazing contact the normal
                    // width is quadratic in the angular half width.
                    double projected_arc=(M_PI/groups)*std::abs(std::real(mid[i]*axis));
                    if(std::abs(std::imag(delta*axis))>small+projected_arc || std::norm(delta)>big*big)
                        mask&=~(Mask(1)<<i);
                }
                if(!mask)return;
            }
        }
        if(depth>=max_depth || (groups>16 && depth>=10 && (mask&(mask-1))==0)){blocked|=mask;return;}
        double h=half*.5;
        for(double x:{-h,h})for(double y:{-h,h})mark(z+Complex(x,y),h,depth+1,mask);
    }
    template<bool WholeDisk=false> Mask scan(Mask wanted=full){
        if(!std::all_of(mass.begin(),mass.end(),[](double m){return m>0 && std::isfinite(m);}))return full;
        double r=g.rho*.999999;
        arc_radius=r*(M_PI/groups)+std::abs(g.rho-r)+1e-13*(1+std::hypot(g.X,g.Y)+r);
        arc_slack=.5*r*(M_PI/groups)*(M_PI/groups)+std::abs(g.rho-r)+1e-13*(1+std::hypot(g.X,g.Y)+r);
        for(int j=0;j<groups;j++)mid[j]=std::polar(r,((j+.5)*128/groups-.5+.219)*2*M_PI/128);
        if constexpr(WholeDisk){
            static_assert(groups==1);
            mid[0]=0;
            arc_radius=arc_slack=g.rho+1e-13*(1+std::hypot(g.X,g.Y)+g.rho);
        }
        // One bounding square covers the union of the three unit disks.
        double xmin=lens[0].real(),xmax=xmin,ymin=lens[0].imag(),ymax=ymin;
        for(auto z:lens){
            xmin=std::min(xmin,z.real());xmax=std::max(xmax,z.real());
            ymin=std::min(ymin,z.imag());ymax=std::max(ymax,z.imag());
        }
        double padding=1.00000000001+1e-13*(std::abs(xmin)+std::abs(xmax)+std::abs(ymin)+std::abs(ymax));
        mark({.5*(xmin+xmax),.5*(ymin+ymax)},padding+.5*std::max(xmax-xmin,ymax-ymin),0,wanted);
        return blocked;
    }
};

using CriticalCover=CriticalGrid<16>;

} // namespace lcbinint::algebraic_boundary::triple::angular_disk_detail
