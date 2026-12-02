#include "lcbinint/magnification/point_source_magnifier.hpp"
#include <optional>
struct Event { double angle, radius; };
struct Jet { double f,h,ft,hr,ht; };
static Jet evaluate_event(const RayGeometry& g,double r,double t) {
    Complex e=std::polar(1.,t), z=r*e, f=z-Complex(g.X,g.Y), shear{}, cubic{};
    auto l=g.lenses();auto m=g.masses();
    for(int i=0;i<3;++i){
        Complex inv=1./std::conj(z-l[i]), term=m[i]*inv;
        f-=term; shear+=term*inv; cubic+=term*inv*inv;
    }
    Complex u=std::conj(e)*shear, fr=e+u, turn=Complex(0,1)*(e-u), ft=r*turn;
    Complex frr=-2.*std::conj(e*e)*cubic;
    auto dot=[](Complex a,Complex b){return std::real(std::conj(a)*b);};
    return {(.5*(std::norm(f)-g.rho*g.rho)),dot(f,fr),dot(f,ft),
            std::norm(fr)+dot(f,frr),dot(fr,ft)+dot(f,turn-Complex(0,r)*frr)};
}
static std::optional<Event> solve_event(const RayGeometry& g,Complex z) {
    double r=std::abs(z),t=std::arg(z);
    for(int k=0;k<30;k++){
        auto a=evaluate_event(g,r,t);
        double det=a.h*a.ht-a.ft*a.hr;
        double dr=(a.ft*a.h-a.f*a.ht)/det,dt=(a.f*a.hr-a.h*a.h)/det;
        if(!std::isfinite(dr+dt))return {};
        if(std::abs(dt)<2e-14 && std::abs(dr)<2e-14*(1+r) &&
           std::abs(a.f)<1e-7*g.rho*g.rho)
            return Event{std::remainder(t,2*M_PI),r};
        double scale=std::max({1.,std::abs(dr)/(.25*r),std::abs(dt)/.25});
        r+=dr/scale;t+=dt/scale;
    }
    return {};
}
// At a regular fold the caustic tangent is the non-null eigenvector
// of the lens Jacobian. Find stationary source-to-caustic distances.
static std::optional<Complex> nearby_fold(const RayGeometry& g,Complex z){
    auto l=g.lenses();auto m=g.masses();
    for(int k=0;k<24;k++){
        Complex offset=z-Complex(g.X,g.Y),shear{},cube{};
        double nearest=1e100;
        for(int j=0;j<3;j++){
            Complex delta=z-l[j],inv=1./std::conj(delta),term=m[j]*inv;
            nearest=std::min(nearest,std::abs(delta));
            offset-=term;shear+=term*inv;cube+=term*inv*inv;
        }
        double mod=std::abs(shear);
        if(!(mod>0))return {};
        Complex tangent=std::polar(1.,.5*std::arg(shear));
        auto dot=[](Complex a,Complex b){return std::real(std::conj(a)*b);};
        double f=mod-1,h=dot(offset,tangent);
        if(std::abs(f)<1e-11 && std::abs(h)<1e-10*g.rho){
            if(std::abs(offset)<1.005*g.rho && std::abs(offset)>0)return offset/std::abs(offset);
            return {};
        }
        Complex sx=-2.*cube,sy=Complex(0,2)*cube;
        auto dh=[&](Complex ds,Complex dmap){return dot(dmap,tangent)+
            dot(offset,Complex(0,.5)*tangent)*std::imag(ds/shear);};
        double fx=dot(shear,sx)/mod,fy=dot(shear,sy)/mod;
        double hx=dh(sx,1.+shear),hy=dh(sy,Complex(0,1)*(1.-shear));
        double det=fx*hy-fy*hx;
        Complex dz((fy*h-hy*f)/det,(hx*f-fx*h)/det);
        if(!std::isfinite(std::abs(dz)))return {};
        z+=dz/std::max(1.,std::abs(dz)/(.45*nearest));
    }
    return {};
}
struct LimbSeeds{
    std::array<Complex,10> z{};
    std::array<bool,10> positive{};
    int count=0;
    bool continue_to(const RayGeometry& g,Complex src,int expected){
        if(expected!=count || expected<4)return false;
        auto lens=g.lenses();auto mass=g.masses();int npositive=0;
        for(int k=0;k<count;k++){
            auto v=z[k];
            for(int iter=0;;iter++){
                Complex f=v-src,shear{};
                for(int j=0;j<3;j++){
                    Complex inv=inverse_conjugate(v-lens[j]),term=mass[j]*inv;
                    f-=term;shear+=term*inv;
                }
                double det=1-std::norm(shear);
                if(!std::isfinite(det) || det==0 || (det>0)!=positive[k])return false;
                if(std::abs(f)<1e-7 && std::abs(f)*(1+std::abs(shear))<=
                    1e-12*std::abs(det)*(1+std::abs(v)))break;
                if(iter==8)return false;
                v-=(f-shear*std::conj(f))/det;
            }
            for(int j=0;j<k;j++)if(std::norm(z[j]-v)<1e-16)return false;
            z[k]=v;npositive+=positive[k];
        }
        return count==2*npositive+2;
    }
};
// Image positions refer to one physical source limb. Transport them between
// rotated primary frames, then solve each frame's tangencies independently.
struct LimbAtlas {
    int samples=0, center=0, largest=0;
    std::array<int,64> counts{};
    Complex origin{}, unit{1,0};
    std::vector<Complex> images;
};
static std::vector<double> cuts_from_limb(const RayGeometry& g,int samples,int& largest_count,int& center_count,std::vector<Complex>* tangencies=nullptr,const std::array<int,16>* counts=nullptr,double rotation=0.,LimbAtlas* atlas=nullptr,Complex origin={},Complex unit={1,0}){
    lcbinint::model::TripleLensGeometry lens;
    lens.masses=g.masses();
    for(int j=0;j<3;j++){auto z=g.lenses()[j];lens.lens_positions[j]={z.real(),z.imag()};}
    lcbinint::magnification::PointSourceMagnifier point;
    std::vector<double> cuts{0,2*M_PI};
    auto add_seed=[&](Complex seed){
        if(!g.domain.contains(seed))return;
        if(auto v=solve_event(g,seed)){
            if(!g.domain.contains(std::polar(v->radius,v->angle)))return;
            double t=v->angle;if(t<0)t+=2*M_PI;
            cuts.push_back(t);
            if(tangencies)tangencies->push_back(std::polar(v->radius,t));
        }
    };
    auto finish=[&](){
        std::sort(cuts.begin(),cuts.end());
        cuts.erase(std::unique(cuts.begin(),cuts.end(),[](double a,double b){return b-a<4e-13;}),cuts.end());
    };
    if(atlas && atlas->samples==samples){
        Complex shift=(atlas->origin-origin)*unit, turn=unit*std::conj(atlas->unit);
        for(auto z:atlas->images)add_seed(shift+z*turn);
        center_count=atlas->center;largest_count=atlas->largest;
        finish();return cuts;
    }
    if(atlas)atlas->images.clear();
    Complex src(g.X,g.Y);
    std::vector<Complex> directions;
    const auto& center=point.triple_image_candidates_cached(lens,{g.X,g.Y});
    center_count=0;
    for(const auto& im:center){
        center_count+=im.physical;
        auto dir=nearby_fold(g,{im.position.x,im.position.y});
        if(dir && std::none_of(directions.begin(),directions.end(),[&](auto v){return std::abs(v-*dir)<1e-7;}))directions.push_back(*dir);
    }
    largest_count=center_count;
    LimbSeeds seeds;
    for(int k=0;k<samples+int(directions.size());k++){
        auto direction=k<samples?std::polar(1.,(k+.375)*2*M_PI/samples):directions[k-samples];
        int known=0;
        if(counts){
            auto angle=k<samples?(k+.375)*2*M_PI/samples:std::arg(direction);
            int index=int(std::floor((angle-rotation)*16/(2*M_PI)+.281/8));
            known=(*counts)[(index%16+16)%16];
        }
        if(atlas && !known){
            double angle=std::arg(direction)-rotation;
            int i=int(std::floor(angle*64/(2*M_PI)+.281/2));
            known=atlas->counts[(i%64+64)%64];
        }
        auto y=src+g.rho*direction;
        if(!known || !seeds.continue_to(g,y,known)){
            const auto& img=point.triple_image_candidates_cached(lens,{y.real(),y.imag()},known);
            seeds.count=0;
            for(const auto& im:img)if(im.physical){
                if(seeds.count==10)throw 8;
                seeds.z[seeds.count]={im.position.x,im.position.y};
                seeds.positive[seeds.count++]=im.jacobian_determinant>0;
            }
        }
        int count=seeds.count;
        for(int j=0;j<count;j++){
            auto seed=seeds.z[j];
            if(atlas)atlas->images.push_back(seed);
            add_seed(seed);
        }
        largest_count=std::max(largest_count,count);
    }
    if(atlas){
        atlas->samples=samples;atlas->center=center_count;atlas->largest=largest_count;
        atlas->unit=unit;atlas->origin=origin;
    }
    finish();return cuts;
}
