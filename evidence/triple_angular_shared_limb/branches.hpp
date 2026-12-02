namespace lcbinint::magnification {
bool triple_ray_seeds(const model::TripleLensGeometry&,SourcePosition,std::array<Complex,10>&);
}
struct BranchSet {
    struct Pair { Complex z,w; double rz,rw; bool physical; };
    std::array<Pair,10> branches{};
    std::array<Complex,3> l;
    std::array<double,3> mass;
    struct Field {Complex f{},shear{};double sum=0, field_error=0, shear_error=0;std::array<double,3> d{};};
    template<bool WithBounds=true>
    Field field(Complex x,bool conjugated)const{
        Field a;
        for(int j=0;j<3;j++){
            auto dx=x-(conjugated?std::conj(l[j]):l[j]);
            auto inv=inverse_conjugate(std::conj(dx));
            if constexpr(WithBounds){
                double distance=complex_magnitude(dx);
                double shift=8*std::numeric_limits<double>::epsilon()*(1+complex_magnitude(x)+complex_magnitude(l[j]));
                a.d[j]=distance-shift;
                if(!(a.d[j]>0)){a.field_error=a.shear_error=INFINITY;}
                else{
                    double q=shift/a.d[j],weight=mass[j]/distance;
                    a.field_error+=weight*q;
                    a.shear_error+=weight/distance*q*(2+q);
                }
            }
            auto term=mass[j]*inv;a.f+=term;a.shear+=term*inv;if constexpr(WithBounds)a.sum+=complex_magnitude(term);
        }
        return a;
    }
    bool reset(const Geometry& g,Complex y){
        l=g.lenses();mass=g.masses();
        lcbinint::model::TripleLensGeometry lens;lens.masses=mass;
        for(int i=0;i<3;i++)lens.lens_positions[i]={l[i].real(),l[i].imag()};
        std::array<Complex,10> seeds;
        if(!lcbinint::magnification::triple_ray_seeds(lens,{y.real(),y.imag()},seeds))return false;
        for(int k=0;k<10;k++)branches[k]={seeds[k],std::conj(y)+field(seeds[k],false).f};
        return true;
    }
    // Bound the difference from the central Jacobian on each complex disk.
    double variation(const Field& f,double radius)const{
        double bound=f.shear_error;
        for(int j=0;j<3;j++){
            double d=f.d[j],h=d-radius;
            if(!(h>0))return INFINITY;
            bound+=(mass[j]/(d*d))*(radius/h)*(2+radius/h);
        }
        return bound;
    }
    bool enclose(Pair& b,Complex y,double source_radius){
        constexpr double eps=64*std::numeric_limits<double>::epsilon();
            Field z,w;Complex f,h,det;
            for(int iter=0;;iter++){
                // Only the terminal Newton step needs the enclosure radii.
                z=field<false>(b.z,false);w=field<false>(b.w,true);
                f=b.z-y-w.f;h=b.w-std::conj(y)-z.f;det=1.-w.shear*z.shear;
                if(!(complex_magnitude(det)>eps*(1+complex_magnitude(w.shear*z.shear))))return false;
                auto dz=(f-w.shear*h)/det,dw=(h-z.shear*f)/det;
                if(complex_magnitude(dz)<1e-12*(1+complex_magnitude(b.z)) && complex_magnitude(dw)<1e-12*(1+complex_magnitude(b.w)))break;
                if(iter>=12 || !std::isfinite(complex_magnitude(dz)+complex_magnitude(dw)))return false;
                b.z-=dz;b.w-=dw;
            }
            // The conjugate-exchange map preserves this system. A symmetric
            // box contains a physical root by uniqueness. Disjoint z and
            // conjugated-w disks contain a nonphysical pair.
            b.physical=complex_magnitude(b.z-std::conj(b.w))<1e-8*(1+complex_magnitude(b.z));
            if(b.physical){
                b.z=.5*(b.z+std::conj(b.w));b.w=std::conj(b.z);
            }
            z=field(b.z,false);w=field(b.w,true);
            f=b.z-y-w.f;h=b.w-std::conj(y)-z.f;det=1.-w.shear*z.shear;
            double inv=1./complex_magnitude(det);
            double ez=source_radius+w.field_error+complex_magnitude(f)+eps*(1+complex_magnitude(b.z)+complex_magnitude(y)+w.sum);
            double ew=source_radius+z.field_error+complex_magnitude(h)+eps*(1+complex_magnitude(b.w)+complex_magnitude(y)+z.sum);
            b.rz=2*inv*(ez+complex_magnitude(w.shear)*ew);b.rw=2*inv*(ew+complex_magnitude(z.shear)*ez);
            if(b.physical)b.rz=b.rw=std::max(b.rz,b.rw);
            auto vz=variation(z,b.rz),vw=variation(w,b.rw);
            const double qz=inv*(vw*b.rw/b.rz+complex_magnitude(w.shear)*vz);
            const double qw=inv*(vz*b.rz/b.rw+complex_magnitude(z.shear)*vw);
            if(!(qz<.45 && qw<.45))return false;
            if(!b.physical && !(complex_magnitude(b.z-std::conj(b.w))>1.01*(b.rz+b.rw)))return false;
        return true;
    }
    int cover(Complex y,double source_radius){
        int count=0;
        for(auto& b:branches){
            if(!enclose(b,y,source_radius))return -1;
            count+=b.physical;
        }
        for(int i=1;i<10;i++)for(int j=0;j<i;j++){
            const auto& a=branches[i];const auto& b=branches[j];
            if(!(complex_magnitude(a.z-b.z)>1.01*(a.rz+b.rz) || complex_magnitude(a.w-b.w)>1.01*(a.rw+b.rw)))return -1;
        }
        return count>=4 && count%2==0?count:-1;
    }
    // Each accepted box contains a distinct solution of the pair equations.
    // Ten disjoint boxes exhaust the degree, even if none of the individual
    // polynomial coordinate frames resolved all ten roots on its own.
    int combined_count(const Geometry& g,Complex y){
        l=g.lenses();mass=g.masses();
        int n=0,physical=0;
        auto accept=[&](Complex z,Complex w){
            Pair b{z,w,0,0,false};
            for(int k=0;k<n;k++)if(complex_magnitude(z-branches[k].z)<=branches[k].rz &&
                complex_magnitude(w-branches[k].w)<=branches[k].rw)return;
            if(!enclose(b,y,0))return;
            for(int k=0;k<n;k++)if(!(complex_magnitude(b.z-branches[k].z)>1.01*(b.rz+branches[k].rz) ||
                complex_magnitude(b.w-branches[k].w)>1.01*(b.rw+branches[k].rw)))return;
            branches[n++]=b;physical+=b.physical;
        };
        for(int j=0;j<3;j++){
            // Translate only. Evaluate every final certificate in the original geometry.
            lcbinint::model::TripleLensGeometry lens;lens.masses=mass;
            for(int k=0;k<3;k++){auto v=l[k]-l[j];lens.lens_positions[k]={v.real(),v.imag()};}
            auto v=y-l[j];std::array<Complex,10> seeds;
            if(!lcbinint::magnification::triple_ray_seeds(lens,{v.real(),v.imag()},seeds))continue;
            for(auto seed:seeds){
                auto z=seed+l[j];auto w=std::conj(y)+field(z,false).f;
                accept(z,w);
                if(n==10)return physical>=4 && physical%2==0?physical:-1;
                accept(std::conj(w),std::conj(z));
                if(n==10)return physical>=4 && physical%2==0?physical:-1;
            }
        }
        return -1;
    }
};
