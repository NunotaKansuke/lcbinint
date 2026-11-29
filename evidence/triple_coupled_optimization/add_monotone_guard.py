from pathlib import Path
p=Path('src/lcbinint/magnification/algebraic_boundary/triple/shape_transport.hpp');s=p.read_text();a=s.index('    template<bool Parameters=true,bool Radial=true>')
s=s[:a]+'''    // Certify that an arc has no interior minimum without a fixed angular
    // scan. A cell is either strictly concave or its first derivative has
    // one sign throughout. Unproved cells keep the existing chart search.
    bool no_interior_minimum(double lo,double hi,int depth=3,const Core* retained=nullptr)const{
        const double half=.5*(hi-lo),mid=lo+half;if(!(half>0&&half<1)){
            if(!depth)return false;return no_interior_minimum(lo,mid,depth-1)&&no_interior_minimum(mid,hi,depth-1);
        }
        Core local;double error=0;if(!retained){sample<false>(mid,error,nullptr,&local);retained=&local;}
        const double pad=1e-12;double first=std::abs(radial),second=first;bool bounded=true;
        for(const auto& lens:std::array<std::pair<Complex,double>,2>{{{Complex(p.a,0),p.m1},{Complex(p.bx,p.by),p.m2}}}){
            const double distance=std::abs(R*retained->w-lens.first)-R*half-pad*(1+R+std::abs(lens.first));if(!(distance>0)){bounded=false;break;}
            const double bound=lens.second*R/(distance*distance);first+=bound;second+=bound*(1+2*R/distance);
        }
        if(bounded){first*=1+pad;second*=1+pad;const double size=(1+pad)*std::abs(retained->g)+half*first+pad;
            const double variation=2*inverse_rho2*(first*first+size*second)*half*(1+pad);
            if(std::abs(retained->angular)>variation+pad*(1+std::abs(retained->angular)))return true;
            const Complex z=R*retained->w,gt=Complex(0,1)*(z-std::conj(z)*retained->shear);
            const double lower=(1-pad)*std::abs(gt)-half*second-pad;if(lower>0&&lower*lower>(1+pad)*size*second)return true;
        }
        if(!depth)return false;return no_interior_minimum(lo,mid,depth-1)&&no_interior_minimum(mid,hi,depth-1);
    }
''' +s[a:];s=s.replace('paired_transport&&ray.strictly_concave(lo.theta,hi.theta,&midpoint_core)','paired_transport&&ray.no_interior_minimum(lo.theta,hi.theta,3,&midpoint_core)');p.write_text(s)
