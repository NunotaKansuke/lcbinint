#include "angular_uniform.hpp"
#include "regular_support.hpp"
#include "lcbinint/magnification/point_source_magnifier.hpp"
#include <cstdint>
namespace lcbinint::algebraic_boundary::triple {
namespace {
using angular_disk_detail::CriticalGrid;
using angular_disk_detail::CriticalCover;
using angular_disk_detail::EscapeTest;
#include "angular/branches.hpp"
std::optional<std::vector<Complex>> certified_images(
        const Geometry& g, Complex target, Complex escape_direction) {
    BranchSet center;
    int count = center.reset(g,target) ? center.cover(target,0) : -1;
    if (count < 4) count = center.combined_count(g,target);
    std::vector<Complex> roots;
    if (count >= 4) {
        for (const auto& pair : center.branches)
            if (pair.physical) roots.push_back(pair.z);
    } else {
        if (!EscapeTest{g,target,escape_direction}.run()) return std::nullopt;
        lcbinint::model::TripleLensGeometry lens;
        lens.masses=g.masses();
        const auto poles=g.lenses();
        for (int j=0;j<3;++j) lens.lens_positions[j]={poles[j].real(),poles[j].imag()};
        lcbinint::magnification::PointSourceMagnifier point;
        for (const auto& image : point.triple_image_candidates_cached(lens,{target.real(),target.imag()},4))
            if (image.physical) roots.emplace_back(image.position.x,image.position.y);
        if (roots.size()!=4) return std::nullopt;
    }
    return roots;
}

// Localize each boundary branch on short source arcs. With no limb
// caustic and disjoint inverse-image balls, neighbours can only connect
// to the corresponding branch. A radial derivative of fixed sign then
// establishes a single boundary endpoint per image-plane angle.
struct StarBranch {
    struct Sample {Complex z;double radius;};
    std::vector<Sample> nodes;
    Complex origin{},u{},v{};
    int sign=0;
};
static std::optional<AngularUniformValue> star_area(const Geometry& g,int n,double atol,double rtol,std::array<double,8>* gradient){
    std::array<double,8> total_gradient{};
    const Complex source(g.X,g.Y);const auto lenses=g.lenses();const auto mass=g.masses();
    const auto phase=[n](int j){return std::polar(1.,2*M_PI*(j+.5)/n);};
    auto seeds=certified_images(g,source+g.rho*phase(0),phase(0));
    if (!seeds) return std::nullopt;
    std::vector<StarBranch> branches;
    for(auto z:*seeds){
        StarBranch branch;
        for(int j=0;j<n;j++){
            Geometry local=g;auto dir=phase(j);auto y=source+g.rho*dir;
            if(j)z=regular_support_detail::solve_image(z,y,g);
            local.X=y.real();local.Y=y.imag();
            local.rho=g.rho*M_PI/n+2e-14*(1+std::abs(source)+g.rho);
            auto bound=regular_support_detail::image_ball(z,local);if(!bound)return std::nullopt;
            branch.nodes.push_back({z,bound->r});
        }
        branches.push_back(std::move(branch));
    }
    // A regular image of the starting limb point need not return to itself
    // after one turn. Join the runs by their unique overlap at the seam.
    std::vector<int> next(branches.size(),-1), incoming(branches.size(),0);
    for(size_t i=0;i<branches.size();++i){
        const auto& left=branches[i];
        for(int j=0;j<n;j++){
            for(size_t k=i+1;k<branches.size();k++){
                auto a=left.nodes[j],b=branches[k].nodes[j];
                if(std::abs(a.z-b.z)<=1.001*(a.radius+b.radius))return std::nullopt;
            }
            int match=-1;
            for(size_t k=0;k<branches.size();k++){
                auto a=left.nodes[j],b=branches[k].nodes[(j+1)%n];
                if(std::abs(a.z-b.z)>1.001*(a.radius+b.radius))continue;
                if(match>=0)return std::nullopt;
                match=int(k);
            }
            if(match<0 || (j+1<n && match!=int(i)))return std::nullopt;
            if(j+1==n){next[i]=match;incoming[match]++;}
        }
    }
    for(int count:incoming)if(count!=1)return std::nullopt;
    std::vector<bool> seen(branches.size());
    double total=0, error=0;int work=0,refinements=0;
    for(size_t i=0;i<branches.size();++i){
        if(seen[i])continue;
        StarBranch branch;
        for(int k=int(i);!seen[k];k=next[k]){
            seen[k]=true;auto& part=branches[k].nodes;
            branch.nodes.insert(branch.nodes.end(),part.begin(),part.end());
        }
        const int length=branch.nodes.size();
        auto anchor=branch.nodes.front().z;
        for(int j=0;j<length;j++){
            auto d=branch.nodes[j].z-anchor;
            auto dir=std::polar(1.,(j+.5)*2*M_PI/length);
            branch.origin+=d/double(length);
            branch.u+=d*(2./length*dir.real());branch.v+=d*(2./length*dir.imag());
        }
        branch.origin+=anchor;
        const double jac=std::abs(std::imag(std::conj(branch.u)*branch.v));if(!(jac>0))return std::nullopt;
        for(int j=0;j<length;j++){
            const auto& node=branch.nodes[j];
            Complex f=node.z-source,shear{};double ds=0,remainder=0,condition=1+std::abs(node.z)+std::abs(source);
            for(int k=0;k<3;k++){
                Complex delta=node.z-lenses[k];double d=std::abs(delta),h=d-node.radius;
                if(!(h>0))return std::nullopt;
                auto inv=inverse_conjugate(delta),term=mass[k]*inv;
                f-=term;shear+=term*inv;condition+=std::abs(term);
                ds+=mass[k]/(d*d)*(node.radius/h)*(2+node.radius/h);
                remainder+=mass[k]*(node.radius/h)*(node.radius/h)/d;
            }
            auto offset=node.z-branch.origin;
            auto mapped=offset+shear*std::conj(offset);
            double H=std::real(std::conj(f)*mapped);
            double delta_f=g.rho*M_PI/n+std::abs(f-g.rho*phase(j%n))+2e-13*condition;
            double B=node.radius;
            double err=delta_f*std::abs(mapped)+g.rho*((1+std::abs(shear))*B+ds*(std::abs(offset)+B));
            // For a displacement v in the inverse-image ball, the lens
            // map F satisfies J(z+v)v = F(z+v)-F(z) + O(v^2).
            // The pole-wise remainder is bounded by m |v|^2/(d h^2).
            // On the limb 2 F(z+v).(F(z+v)-f) is exactly
            // rho^2-|f|^2+|F(z+v)-f|^2. This removes the large
            // isotropic Jacobian norm of an elongated image.
            const double noise=2e-13*condition;
            double mapped_error=delta_f*std::abs(mapped)
                +.5*(std::abs(g.rho*g.rho-std::norm(f))+delta_f*delta_f)
                +g.rho*(remainder+ds*std::abs(offset))
                +noise*(std::abs(mapped)+g.rho+noise);
            if(!(std::abs(H)>1.001*std::min(err,mapped_error)))return std::nullopt;
            int sign=H>0?1:-1;if(branch.sign && sign!=branch.sign)return std::nullopt;
            branch.sign=sign;
        }
        // The traced loop gives a nearby radial starting value even when
        // the best affine ellipse is a poor predictor of the true radius.
        std::vector<std::pair<double,double>> polar;
        const double det=std::imag(std::conj(branch.u)*branch.v);
        for(const auto& node:branch.nodes){
            Complex d=node.z-branch.origin;
            Complex uv(std::imag(std::conj(d)*branch.v)/det,std::imag(std::conj(branch.u)*d)/det);
            polar.emplace_back(std::arg(uv),complex_magnitude(uv));
        }
        std::sort(polar.begin(),polar.end());
        auto first=polar.front(),last=polar.back();
        polar.emplace_back(first.first+2*M_PI,first.second);
        polar.insert(polar.begin(),{last.first-2*M_PI,last.second});
        double radial_error=0;
        const double scale=jac/(g.rho*g.rho);
        if(!(scale>0 && std::isfinite(scale)))return std::nullopt;
        // Translate the local chart with its image and dilate it with rho.
        // These coordinate velocities can be chosen freely at this geometry.
        // They cancel the leading translation and normalization terms before
        // summation, particularly important for small disks.
        const auto directions=[&](const std::array<Complex,3>& inv) {
            const Complex a=mass[1]*inv[1]*inv[1], b=mass[2]*inv[2]*inv[2];
            return std::array<Complex,8>{1.,Complex(0,1),0.,inv[1]-inv[0],
                                          inv[2]-inv[0],a,b,Complex(0,-1)*b};
        };
        std::array<Complex,8> velocity{};
        std::array<double,8> tangent_sum{}, previous_tangent{}, previous_delta{};
        previous_delta.fill(INFINITY);
        if(gradient){
            Complex shear{};
            std::array<Complex,3> inverse;
            for(int j=0;j<3;++j){
                inverse[j]=inverse_conjugate(branch.origin-lenses[j]);
                shear+=mass[j]*inverse[j]*inverse[j];
            }
            const auto rhs=directions(inverse);
            const double determinant=1-std::norm(shear);
            if(std::isfinite(determinant) && std::abs(determinant)>1e-8)
                for(int j=0;j<8;++j)velocity[j]=(rhs[j]-shear*std::conj(rhs[j]))/determinant;
        }
        const auto radial=[&](double angle){
            ++work;
            Complex line=branch.u*cos(angle)+branch.v*sin(angle);double theta0=std::remainder(angle,2*M_PI);
            auto right=std::lower_bound(polar.begin()+1,polar.end(),std::make_pair(theta0,0.));
            auto left=right-1;double width=right->first-left->first;
            double r=width>0?left->second+(theta0-left->first)/width*(right->second-left->second):right->second;
            for(int k=0;k<16;k++){
                Complex z=branch.origin+r*line,f=z-source,shear{};
                double condition=1+complex_magnitude(z)+complex_magnitude(source);
                std::array<Complex,3> endpoint_inverse;
                for(int j=0;j<3;j++){
                    auto inv=inverse_conjugate((branch.origin-lenses[j])+r*line),t=mass[j]*inv;f-=t;shear+=t*inv;condition+=complex_magnitude(t);
                    if(gradient)endpoint_inverse[j]=inv;
                }
                double den=std::real(std::conj(f)*(line+shear*std::conj(line)));
                double dr=(std::norm(f)-g.rho*g.rho)/(2*den);
                if(std::abs(dr)<1e-10 && std::abs(std::norm(f)/(g.rho*g.rho)-1)<2e-9){
                    auto theta=std::arg(f);if(theta<0)theta+=2*M_PI;
                    for(int j=std::min(n-1,int(theta*n/(2*M_PI)));j<length;j+=n){
                        auto& b=branch.nodes[j];if(std::abs(z-b.z)<=b.radius){
                            // Convert residual and field roundoff into area units
                            // using the local radial slope at the polished endpoint.
                            const double uncertainty=std::abs(dr)+32*std::numeric_limits<double>::epsilon()*
                                (r+condition*g.rho/std::abs(den));
                            radial_error=std::max(radial_error,scale*(2*r+uncertainty)*uncertainty);
                            if(gradient){
                                const auto rhs=directions(endpoint_inverse);
                                for(int axis=0;axis<8;++axis){
                                    const Complex motion=axis==2?r*line/g.rho:velocity[axis];
                                    const Complex field=rhs[axis]-motion-shear*std::conj(motion);
                                    const double normal=std::real(std::conj(f)*field)+(axis==2?g.rho:0.);
                                    tangent_sum[axis]+=2*scale*r*normal/den;
                                }
                            }
                            return r*r;
                        }
                    }
                    return double(NAN);
                }
                r-=dr;if(!(r>0 && std::isfinite(r)))return double(NAN);
            }
            return double(NAN);
        };
        double sum=0;
        for(int j=0;j<8;j++)sum+=radial((j+.125)*2*M_PI/8);
        if(gradient)for(int j=0;j<8;++j)previous_tangent[j]=tangent_sum[j]/8;
        double previous=sum/8, previous_change=INFINITY;
        for(int m=16;m<=2048;m*=2){
            for(int j=1;j<m;j+=2)sum+=radial(2*M_PI*j/m+2*M_PI*.125/8);
            const double mean=sum/m, area=mean*scale;
            if(!(area>0 && std::isfinite(area)))return std::nullopt;
            const double change=scale*std::abs(mean-previous);
            const double estimate=4*std::max(change,previous_change)+radial_error+
                64*std::numeric_limits<double>::epsilon()*area;
            ++refinements;
            const double allowance=atol/branches.size()+rtol*area;
            bool gradient_ready=true;
            if(gradient)for(int j=0;j<8;++j){
                const double current=tangent_sum[j]/m, change_grad=std::abs(current-previous_tangent[j]);
                gradient_ready &= std::isfinite(current) && 4*std::max(change_grad,previous_delta[j])
                    <= (atol+rtol)/branches.size()+rtol*std::abs(current);
                previous_tangent[j]=current;
                previous_delta[j]=change_grad;
            }
            if(estimate<=allowance && gradient_ready){
                if(gradient)for(int j=0;j<8;++j)total_gradient[j]+=branch.sign*previous_tangent[j];
                total+=branch.sign*area;
                error+=estimate;
                break;
            }
            if(m==2048 || radial_error>allowance)return std::nullopt;
            previous=mean;
            previous_change=change;
        }
    }
    if(!(total>0 && std::isfinite(total) && error<=atol+rtol*total))return std::nullopt;
    if(gradient)*gradient=total_gradient;
    return AngularUniformValue{total,error,work,refinements};
}

// Compare the symmetric disk average to the central image. Its linear
// Taylor term integrates to zero; the quadratic remainder uses the rms
// source radius. Bound the derivatives along a unit source displacement.
double central_disk_error(const Geometry& g,const regular_support_detail::Disk& disk,
                          double max_mu,double rms_radius,double sample_mean) {
    using regular_support_detail::eps;
    const auto mass=g.masses();const auto pole=g.lenses();
    Complex residual=disk.z-Complex(g.X,g.Y),shear{};
    double condition=1+std::abs(disk.z)+std::hypot(g.X,g.Y),s=0,t=0,u=0;
    for(int j=0;j<3;++j){
        const Complex delta=disk.z-pole[j];
        const double gap=std::abs(delta)-disk.r-eps*(1+std::abs(disk.z)+std::abs(pole[j]));
        if(!(gap>0))return INFINITY;
        const double inv=1/gap;
        const double deflection=(mass[j]+regular_support_detail::dm)*inv;
        condition+=deflection*(1+inv*(1+std::abs(disk.z)+std::abs(pole[j])));
        s+=deflection*inv;t+=deflection*inv*inv;u+=deflection*inv*inv*inv;
        const Complex v=inverse_conjugate(delta);
        residual-=mass[j]*v;shear+=mass[j]*v*v;
    }
    const double displacement=std::abs(residual)+eps*condition;
    if(!(displacement<g.rho))return INFINITY;
    const double image_speed=(1+s)*max_mu;
    const double dk=2*t*image_speed;
    const double ddk=(6*u+4*t*t*image_speed)*image_speed*image_speed;
    const double dd=2*s*dk, ddd=2*(dk*dk+s*ddk);
    const double dm=dd*max_mu*max_mu;
    const double hessian=(2*dd*dd*max_mu+ddd)*max_mu*max_mu;
    const double center=1/std::abs(1-std::norm(shear));
    const double arithmetic=eps*(1+s*s)*max_mu*max_mu+eps*(1+center+std::abs(sample_mean));
    return (1+eps)*(std::abs(sample_mean-center)+.5*hessian*rms_radius*rms_radius+
                    dm*displacement+arithmetic);
}

} // namespace

// Over a regular source disk the flux is a positive weighted average
// of point magnifications. Bound it over each entire inverse-image disk.
std::optional<AngularUniformValue> bounded_limb_disk_value(
        const Geometry& g, double limb, double atol, double rtol, std::array<double,8>* gradient) {
    if (gradient) gradient->fill(0);
    CriticalGrid<1> critical{g};
    if (critical.scan<true>()) return std::nullopt;
    const Complex source(g.X,g.Y);
    auto roots=certified_images(g,source,{1.,0.});
    if (!roots) return std::nullopt;
    // Four directions at the brightness-weighted rms radius integrate the
    // constant and quadratic source terms exactly for linear limb darkening.
    const double radius=g.rho*std::sqrt((.5-7*limb/30)/(1-limb/3));
    const auto poles=g.lenses();
    const auto masses=g.masses();
    std::vector<regular_support_detail::Disk> disks;
    double value=0, error=0;
    for (auto z : *roots) {
        auto disk=regular_support_detail::image_ball(z,g);
        if (!disk) return std::nullopt;
        for (const auto& other : disks)
            if (std::abs(disk->z-other.z)<=1.001*(disk->r+other.r)) return std::nullopt;
        disks.push_back(*disk);
        auto bounds=regular_support_detail::component_magnification_bounds(*disk,g);
        if (!bounds) return std::nullopt;
        double average=0;
        for (Complex offset : {Complex(radius,0),Complex(-radius,0),
                               Complex(0,radius),Complex(0,-radius)}) {
            const Complex image=regular_support_detail::solve_image(z,source+offset,g);
            Complex shear{},third{};
            std::array<Complex,3> inverse;
            for (int j=0;j<3;++j) {
                const auto inv=inverse_conjugate(image-poles[j]);
                inverse[j]=inv;
                const Complex term=masses[j]*inv*inv;
                shear+=term;
                if (gradient) third+=term*inv;
            }
            const double det=1-std::norm(shear);
            average+=.25/std::abs(det);
            if (gradient) {
                if (!(std::abs(image-disk->z)<=disk->r && std::isfinite(det) && det!=0))
                    return std::nullopt;
                // Implicit tangent of this same inverse image. Contract the
                // inverse Jacobian once for all eight parameter directions.
                const Complex weight=std::conj(shear)*third;
                const Complex adjoint=(-2./det)*(std::conj(weight)-weight*std::conj(shear));
                const double scale=.5*std::copysign(1.,det)/(det*det);
                const auto add=[&](int axis,Complex rhs,Complex direct) {
                    (*gradient)[axis]+=scale*std::real(adjoint*rhs+std::conj(shear)*direct);
                };
                add(0,1.,0.);add(1,Complex(0,1),0.);add(2,offset/g.rho,0.);
                for(int j=1;j<3;++j) {
                    const Complex inv=inverse[j],square=inv*inv;
                    add(2+j,inv-inverse[0],square-inverse[0]*inverse[0]);
                    const Complex shift=masses[j]*square;
                    add(4+j,shift,2.*shift*inv);
                    if(j==2)add(7,Complex(0,-1)*shift,Complex(0,-2)*shift*inv);
                }
            }
        }
        if (!std::isfinite(average)) return std::nullopt;
        value+=average;
        double component_error=std::max(average-bounds->first,bounds->second-average);
        if(component_error>(atol+rtol*average)/roots->size())
            component_error=std::min(component_error,central_disk_error(g,*disk,bounds->second,radius,average));
        error+=component_error;
    }
    error+=64*std::numeric_limits<double>::epsilon()*value;
    if (!(value>0 && error<=atol+rtol*value)) return std::nullopt;
    if(gradient)for(double d:*gradient)if(!std::isfinite(d))return std::nullopt;
    return AngularUniformValue{value,error,int(4*roots->size()),0};
}

std::optional<AngularUniformValue> angular_uniform_value(const Geometry& g,double atol,double rtol,std::array<double,8>* gradient){
    if(!(g.rho>0 && std::isnormal(g.rho*g.rho)))return std::nullopt;
    CriticalCover coarse{g};
    unsigned blocked=coarse.scan();
    if(blocked){
        uint64_t wanted=0;
        for(int j=0;j<16;j++)if(blocked&(1u<<j))wanted|=uint64_t(15)<<(4*j);
        CriticalGrid<64> refined{g};
        if(refined.scan(wanted))return std::nullopt;
    }
    if(auto result=star_area(g,32,atol,rtol,gradient))return result;
    return star_area(g,64,atol,rtol,gradient);
}
} // namespace lcbinint::algebraic_boundary::triple
