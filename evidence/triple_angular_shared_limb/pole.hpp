// In an isolated disk centred on a pole the lens equation is a complex
// fixed point for its displacement. Prove existence and uniqueness on
// the whole disk before integrating the smooth inverse Jacobian.
static bool pole_integral(const Geometry& g,int idx,double R,double limb,bool grad,int phase,double* out){
    auto l=g.lenses();auto m=g.masses();Complex source(g.X,g.Y),w=l[idx]-source;
    double tail=R+g.rho,lipschitz=1.;
    for(int j=0;j<3;j++)if(j!=idx){
        auto delta=l[idx]-l[j];double dist=std::abs(delta);
        w-=m[j]/std::conj(delta);
        tail+=m[j]*R/(dist*(dist-R));lipschitz+=m[j]/((dist-R)*(dist-R));
    }
    double lower=std::abs(w)-tail;
    if(!(lower>0 && m[idx]/lower<R && m[idx]*lipschitz/(lower*lower)<.75))return false;
    auto image=[&](double rad,Complex e,std::array<Complex,3>& inv,std::array<Complex,3>& sh,Complex& shear,double& det){
            Complex s=source+g.rho*rad*e,offset{};
            bool done=false;
            for(int it=0;it<100;it++){
                Complex b=l[idx]-s+offset;
                for(int j=0;j<3;j++)if(j!=idx)b-=m[j]/std::conj((l[idx]-l[j])+offset);
                Complex next=m[idx]/std::conj(b);
                if(std::abs(next-offset)<4e-15*std::abs(next)){offset=next;done=true;break;}
                offset=next;
            }
            if(!done)return false;
            shear={};
            for(int j=0;j<3;j++){inv[j]=1./std::conj((l[idx]-l[j])+offset);sh[j]=m[j]*inv[j]*inv[j];shear+=sh[j];}
            det=1-std::norm(shear);
            return det<0 && std::isfinite(det);
    };
    if(!grad && !limb){
        auto quadrature=[&](auto rule,int angles){
            double flux=0;
            for(int j=0;j<angles;j++){
                auto e=std::polar(1.,2*M_PI*(j+.27+.21*(phase%2))/angles);
                for(size_t k=0;k<rule.abscissa().size();k++)for(int sign:{-1,1}){
                    double r=std::sqrt(.5*(1+sign*rule.abscissa()[k]));
                    std::array<Complex,3> inv,sh;Complex shear;double det;
                    if(!image(r,e,inv,sh,shear,det))return double(NAN);
                    flux+=rule.weights()[k]/std::abs(det);
                }
            }
            return flux/(2*angles);
        };
        double coarse=quadrature(boost::math::quadrature::gauss<double,2>{},6);
        double fine=quadrature(boost::math::quadrature::gauss<double,4>{},12);
        if(std::isfinite(fine) && std::abs(fine-coarse)<2e-9*std::max(1.,fine)){
            out[0]+=fine;return true;
        }
    }
    int angles=16+(phase%2)*8;
    for(int a=0;a<angles;a++){
        Complex e=std::polar(1.,(a+.27+.21*(phase%2))*2*M_PI/angles);
        for(int k=0;k<8;k++)for(double sign:{-1.,1.}){
            double u=(1+sign*Rule::abscissa()[k])*M_PI/4,rad=sin(u),mu=cos(u);
            double weight=(2./angles)*Rule::weights()[k]*M_PI/4*rad*mu*(1-limb+limb*mu)/(1-limb/3.);
            std::array<Complex,3> inv,sh;Complex shear;double det;
            if(!image(rad,e,inv,sh,shear,det))return false;
            double mag=1/std::abs(det);
            out[0]+=weight*mag;
            if(!grad)continue;
            for(int col=0;col<8;col++){
                std::array<Complex,3> dl{};std::array<double,3> dm{};
                Complex ds{};
                switch(col){
                    case 0:ds=1.;break;case 1:ds=Complex(0,1);break;
                    case 2:ds=rad*e;break;case 3:dm={-1,1,0};break;
                    case 4:dm={-1,0,1};break;case 5:dl[1]=1.;break;
                    case 6:dl[2]=1.;break;case 7:dl[2]=Complex(0,1);break;
                }
                Complex rhs=ds-dl[idx];
                for(int j=0;j<3;j++)rhs+=dm[j]*inv[j]+sh[j]*std::conj(dl[j]-dl[idx]);
                Complex dz=(rhs-shear*std::conj(rhs))/det,dsh{};
                for(int j=0;j<3;j++)dsh+=dm[j]*inv[j]*inv[j]-2.*sh[j]*inv[j]*std::conj(dz+(dl[idx]-dl[j]));
                out[1+col]+=weight*mag*(2*std::real(std::conj(shear)*dsh)/det);
            }
        }
    }
    return true;
}
