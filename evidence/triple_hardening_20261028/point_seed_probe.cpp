#include "lcbinint/model/triple_lens_geometry.hpp"
#include "lcbinint/magnification/point_source_magnifier.hpp"
#include <iostream>
#include <iomanip>
#include <cmath>
#include <complex>
using namespace lcbinint;
static SourcePosition polish_triple_image_root_high_precision(
    const model::TripleLensGeometry& geometry,
    SourcePosition source,
    SourcePosition z)
{
    constexpr int kMaxIter = 80;
    constexpr long double kTol = 1.0e-18L;
    long double zx = static_cast<long double>(z.x);
    long double zy = static_cast<long double>(z.y);
    const long double source_x = static_cast<long double>(source.x);
    const long double source_y = static_cast<long double>(source.y);
    for (int iter = 0; iter < kMaxIter; ++iter) {
        long double sx = 0.0L, sy = 0.0L, dxx = 0.0L, dxy = 0.0L;
        for (std::size_t i = 0; i < geometry.lens_positions.size(); ++i) {
            const long double lens_x = static_cast<long double>(geometry.lens_positions[i].x);
            const long double lens_y = static_cast<long double>(geometry.lens_positions[i].y);
            const long double mass = static_cast<long double>(geometry.masses[i]);
            const long double dx = zx - lens_x;
            const long double dy = zy - lens_y;
            const long double d2 = dx * dx + dy * dy;
            if (d2 == 0.0L) {
                return z;
            }
            const long double d4 = d2 * d2;
            sx += mass * dx / d2;
            sy += mass * dy / d2;
            dxx += mass * (dy * dy - dx * dx) / d4;
            dxy += mass * 2.0L * dx * dy / d4;
        }
        const long double fx = zx - sx - source_x;
        const long double fy = zy - sy - source_y;
        if ((fx < 0.0L ? -fx : fx) + (fy < 0.0L ? -fy : fy) < kTol) { break; }
        const long double j00 = 1.0L - dxx;
        const long double j01 = dxy;
        const long double j11 = 1.0L + dxx;
        const long double det = j00 * j11 - j01 * j01;
        const long double abs_det = det < 0.0L ? -det : det;
        if (abs_det < 1.0e-35L) { break; }
        zx -= (j11 * fx - j01 * fy) / det;
        zy -= (j00 * fy - j01 * fx) / det;
    }
    return {static_cast<double>(zx), static_cast<double>(zy)};
}


int recover(magnification::PointSourceMagnifier& solver,const model::TripleLensGeometry& geo,SourcePosition src){
 using C=std::complex<double>;auto images=solver.triple_image_candidates_cached(geo,src);int count=0;for(auto z:images)count+=z.physical;
 for(int k=0;k<3;++k){C pole(geo.lens_positions[k].x,geo.lens_positions[k].y),d=C(src.x,src.y)-pole;bool valid=true;
 for(int j=0;j<3;++j)if(j!=k){C other(geo.lens_positions[j].x,geo.lens_positions[j].y);if(pole==other){valid=false;break;}d+=geo.masses[j]/std::conj(pole-other);}
 double distance=std::abs(d);if(!valid||!(distance>0))continue;double r=-2*geo.masses[k]/(distance+std::hypot(distance,2*std::sqrt(geo.masses[k])));C seed=pole+r*(d/distance);auto z=polish_triple_image_root_high_precision(geo,src,{seed.real(),seed.imag()});bool duplicate=false;for(auto old:images)if(old.physical&&std::hypot(z.x-old.position.x,z.y-old.position.y)<1e-8)duplicate=true;if(duplicate)continue;
 auto yy=solver.triple_lens_equation(geo,z);double residual=std::hypot(yy.x-src.x,yy.y-src.y);C shear{};for(int j=0;j<3;++j){C inv=1./std::conj(C(z.x-geo.lens_positions[j].x,z.y-geo.lens_positions[j].y));shear+=geo.masses[j]*inv*inv;}double det=1-std::norm(shear);
 std::fprintf(stderr,"SEED k=%d res=%.17g det=%.17g position=[%.17g,%.17g]\n",k,residual,det,z.x,z.y);
 if(residual<=1e-7&&det<0&&std::isfinite(det)){images.push_back({z,det,residual,true});++count;}
 }return count;
}

int main(){double t0,u0,tE,alpha,s,q,q2,sep,ang,rho,limb,tol;int n;std::cin>>t0>>u0>>tE>>alpha>>s>>q>>q2>>sep>>ang>>rho>>limb>>tol>>n;auto geo=model::make_triple_lens_geometry_vbm(s,q,sep,ang,q2);magnification::PointSourceMagnifier warm;
 for(int i=0;i<n;++i){double t;std::cin>>t;for(int phase=0;phase<2;++phase){double a=alpha+phase*2*std::acos(-1.),tau=(t-t0)/tE;SourcePosition src{tau*std::cos(a)-u0*std::sin(a),tau*std::sin(a)+u0*std::cos(a)};magnification::PointSourceMagnifier cold;auto w=warm.triple_mag0(geo,src),c=cold.triple_mag0(geo,src);std::cout<<std::setprecision(17)<<"{\"index\":"<<i<<",\"phase\":"<<phase<<",\"warm_count\":"<<w.image_count<<",\"recovered_count\":"<<recover(warm,geo,src)<<",\"cold_count\":"<<c.image_count<<",\"warm_mu\":"<<w.magnification<<",\"cold_mu\":"<<c.magnification<<",\"retry\":"<<w.root_used_cold_retry<<",\"wide\":"<<w.root_used_high_precision<<",\"images\":[";bool first=true;if(w.image_count<4||w.image_count%2)for(auto z:warm.triple_image_candidates_cached(geo,src)){if(!first)std::cout<<',';first=false;std::cout<<"["<<z.position.x<<','<<z.position.y<<','<<z.residual<<','<<z.jacobian_determinant<<','<<z.physical<<"]";}std::cout<<"]}\n";}}
}
