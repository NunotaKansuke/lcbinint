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
static int star_area(const Geometry& g,int n,double* out){
    const Complex source(g.X,g.Y);const auto lenses=g.lenses();const auto mass=g.masses();
    const auto phase=[n](int j){return std::polar(1.,2*M_PI*(j+.5)/n);};
    BranchSet initial;
    Complex target=source+g.rho*phase(0);
    int count=initial.reset(g,target)?initial.cover(target,0):-1;
    if(count<4)count=initial.combined_count(g,target);
    std::vector<Complex> seeds;
    if(count>=4){
        for(const auto& pair:initial.branches)if(pair.physical)seeds.push_back(pair.z);
    }else{
        if(!EscapeTest{g,target,phase(0)}.run())return 0;
        lcbinint::model::TripleLensGeometry lens;lens.masses=mass;
        for(int j=0;j<3;j++)lens.lens_positions[j]={lenses[j].real(),lenses[j].imag()};
        lcbinint::magnification::PointSourceMagnifier point;
        for(const auto& im:point.triple_image_candidates_cached(lens,{target.real(),target.imag()},4))
            if(im.physical)seeds.emplace_back(im.position.x,im.position.y);
        if(seeds.size()!=4)return 0;
    }
    std::vector<StarBranch> branches;
    for(auto z:seeds){
        StarBranch branch;
        for(int j=0;j<n;j++){
            Geometry local=g;auto dir=phase(j);auto y=source+g.rho*dir;
            if(j)z=regular_support_detail::solve_image(z,y,g);
            local.X=y.real();local.Y=y.imag();
            local.rho=g.rho*M_PI/n+2e-14*(1+std::abs(source)+g.rho);
            auto bound=regular_support_detail::image_ball(z,local);if(!bound)return 0;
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
                if(std::abs(a.z-b.z)<=1.001*(a.radius+b.radius))return 0;
            }
            int match=-1;
            for(size_t k=0;k<branches.size();k++){
                auto a=left.nodes[j],b=branches[k].nodes[(j+1)%n];
                if(std::abs(a.z-b.z)>1.001*(a.radius+b.radius))continue;
                if(match>=0)return 0;
                match=int(k);
            }
            if(match<0 || (j+1<n && match!=int(i)))return 0;
            if(j+1==n){next[i]=match;incoming[match]++;}
        }
    }
    for(int count:incoming)if(count!=1)return 0;
    std::vector<bool> seen(branches.size());
    double total=0;int work=0;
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
        const double jac=std::abs(std::imag(std::conj(branch.u)*branch.v));if(!(jac>0))return 0;
        for(int j=0;j<length;j++){
            const auto& node=branch.nodes[j];
            Complex f=node.z-source,shear{};double ds=0,remainder=0,condition=1+std::abs(node.z)+std::abs(source);
            for(int k=0;k<3;k++){
                Complex delta=node.z-lenses[k];double d=std::abs(delta),h=d-node.radius;
                if(!(h>0))return 0;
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
            if(!(std::abs(H)>1.001*std::min(err,mapped_error)))return 0;
            int sign=H>0?1:-1;if(branch.sign && sign!=branch.sign)return 0;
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
        const auto radial=[&](double angle){
            Complex line=branch.u*cos(angle)+branch.v*sin(angle);double theta0=std::remainder(angle,2*M_PI);
            auto right=std::lower_bound(polar.begin()+1,polar.end(),std::make_pair(theta0,0.));
            auto left=right-1;double width=right->first-left->first;
            double r=width>0?left->second+(theta0-left->first)/width*(right->second-left->second):right->second;
            for(int k=0;k<16;k++){
                Complex z=branch.origin+r*line,f=z-source,shear{};
                for(int j=0;j<3;j++){
                    auto inv=inverse_conjugate((branch.origin-lenses[j])+r*line),t=mass[j]*inv;f-=t;shear+=t*inv;
                }
                double den=std::real(std::conj(f)*(line+shear*std::conj(line)));
                double dr=(std::norm(f)-g.rho*g.rho)/(2*den);
                if(std::abs(dr)<1e-10 && std::abs(std::norm(f)/(g.rho*g.rho)-1)<2e-9){
                    auto theta=std::arg(f);if(theta<0)theta+=2*M_PI;
                    for(int j=std::min(n-1,int(theta*n/(2*M_PI)));j<length;j+=n){
                        auto& b=branch.nodes[j];if(std::abs(z-b.z)<=b.radius)return r*r;
                    }
                    return double(NAN);
                }
                r-=dr;if(!(r>0 && std::isfinite(r)))return double(NAN);
            }
            return double(NAN);
        };
        double sum=0;
        for(int j=0;j<8;j++)sum+=radial((j+.125)*2*M_PI/8);
        double prev=sum/8;
        for(int m=16;;m*=2){
            for(int j=1;j<m;j+=2)sum+=radial(2*M_PI*j/m+2*M_PI*.125/8);
            double mean=sum/m;work+=m/2;
            if(!std::isfinite(mean))return 0;
            if(m>=32 && std::abs(mean-prev)<2e-9*mean){total+=branch.sign*mean*jac/(g.rho*g.rho);break;}
            if(m>=256)return 0;
            prev=mean;
        }
    }
    if(!(total>0))return 0;
    out[0]=total;return work;
}
