// A circle on which the source has no image separates complete image components.
struct Domain {
    std::array<Complex,2> center{};
    std::array<double,2> radius{};
    int count=0, selected=-1;
    bool contains(Complex z)const{
        for(int i=0;i<count;i++)if(std::norm(z-center[i])<radius[i]*radius[i])return selected==i;
        return selected<0;
    }
};
static Domain separate(const Geometry& g,int main){
    Domain d;auto lens=g.lenses();auto mass=g.masses();

    for(int i=0;i<3;i++)if(i!=main){
        double nearest=INFINITY;Complex w=lens[i]-Complex(g.X,g.Y);
        for(int j=0;j<3;j++)if(j!=i){
            Complex delta=lens[i]-lens[j];nearest=std::min(nearest,std::abs(delta));
            w-=mass[j]/std::conj(delta);
        }
        for(double f:{.24,.12,.06,.03,.015}){
            double r=nearest*f,bound=r+g.rho,lip=1.;
            for(int j=0;j<3;j++)if(j!=i){
                double dist=std::abs(lens[i]-lens[j]);bound+=mass[j]*r/(dist*(dist-r));lip+=mass[j]/((dist-r)*(dist-r));
            }
            double lower=std::abs(w)-bound-1e-12*(1+bound+std::abs(w));
            if(lower>mass[i]/r && mass[i]*lip<.75*lower*lower){
                d.center[d.count]=lens[i];d.radius[d.count++]=r;break;
            }
        }
    }
    return d;
}
