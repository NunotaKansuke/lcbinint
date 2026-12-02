#include "algebraic_boundary/triple/geometry.hpp"
#include <gsl/gsl_poly.h>
#include <boost/math/quadrature/gauss.hpp>
#include <algorithm>
#include <vector>
using namespace lcbinint::algebraic_boundary::triple;
using Poly=std::array<Complex,5>;
using LimbRule=boost::math::quadrature::gauss<double,32>;
using Rule=boost::math::quadrature::gauss<double,16>;
#include "algebraic_boundary/triple/integrator.hpp"
#include "algebraic_boundary/triple/regular_support.hpp"
#include "domain.hpp"
#include "critical.hpp"
struct RayGeometry : Geometry {
    Complex origin;
    Domain domain{};
    std::array<Complex,3> lenses()const{
        auto l=Geometry::lenses();for(auto& z:l)z-=origin;return l;
    }
};
template<bool WithGradient=false,bool EstimateError=false>
inline Evaluation<WithGradient> evaluate(double R, double theta, const RayGeometry& p) {
    const Complex w(std::cos(theta),std::sin(theta)), z=R*w;
    const auto lenses=p.lenses(); const auto masses=p.masses();
    Complex g=z-Complex(p.X,p.Y);
    std::array<Complex,3> inverse{};
    for (int j=0;j<3;++j) {
        // Zero-mass poles are removable, but derivatives there are not defined.
        const auto den=std::conj(z-lenses[j]);
        if (std::norm(den)==0) {
            if constexpr (!WithGradient) { if (masses[j]==0) continue; }
            throw std::domain_error("triple evaluation at lens pole");
        }
        inverse[j]=inverse_conjugate(z-lenses[j]);
        g-=masses[j]*inverse[j];
    }
    const double invrho2=1/(p.rho*p.rho);
    Evaluation<WithGradient> out{};
    out.phi=1-std::norm(g)*invrho2;
    if constexpr(EstimateError && !WithGradient) {
        double deflection=0,shear_bound=0;
        for(int j=0;j<3;++j) {
            deflection+=masses[j]*std::abs(inverse[j]);
            shear_bound+=masses[j]*std::norm(inverse[j]);
        }
        const double eps=std::numeric_limits<double>::epsilon();
        const double delta=32*eps*(R+std::hypot(p.X,p.Y)+deflection+R*shear_bound);
        out.roundoff=(2*std::abs(g)*delta+delta*delta)*invrho2+
            16*eps*(1+std::norm(g)*invrho2);
        out.angular_sensitivity=2*std::abs(g)*R*(1+shear_bound)*invrho2;
    }
    if constexpr (WithGradient) {
        const auto derivative=[&](Complex dg) {
            return -2*std::real(std::conj(g)*dg)*invrho2;
        };
        Complex shear=0;
        for(int j=0;j<3;++j) shear+=masses[j]*inverse[j]*inverse[j];
        out.dtheta=derivative(Complex(0,1)*(z-std::conj(z)*shear));
        out.dR=derivative(w+std::conj(w)*shear);
        out.dp={derivative(-1.0),derivative(Complex(0,-1)),
            2*std::norm(g)*invrho2/p.rho,
            derivative(inverse[0]-inverse[1]),
            derivative(inverse[0]-inverse[2]),
            derivative(-masses[1]*inverse[1]*inverse[1]),
            derivative(-masses[2]*inverse[2]*inverse[2]),
            derivative(Complex(0,1)*masses[2]*inverse[2]*inverse[2])};
    }
    return out;
}

// Every image interval uses the same sine-mapped Gauss nodes for a given
// subdivision count. The four immutable tables occupy 12 KiB altogether.
struct RadialNode { double fraction, cosine, weight; };
static const std::vector<RadialNode>& radial_nodes(int cells) {
    static const auto tables = [] {
        std::array<std::vector<RadialNode>, 4> result;
        for (int level = 0; level < 4; ++level) {
            int n = 1 << level;
            for (int cell = 0; cell < n; ++cell)
                for (int j = 0; j < 16; ++j)
                    for (double sign : {-1., 1.}) {
                        double angle = ((cell + .5 + .5 * sign * LimbRule::abscissa()[j]) / n - .5) * M_PI;
                        result[level].push_back({.5 * (1 + sin(angle)), .5 * cos(angle),
                                                M_PI / (2*n) * LimbRule::weights()[j]});
                    }
        }
        return result;
    }();
    switch (cells) {
        case 1: return tables[0];
        case 2: return tables[1];
        case 4: return tables[2];
        case 8: return tables[3];
        default: throw std::logic_error("unsupported radial subdivision count");
    }
}

#include "isolate.hpp"
struct Trial {
    RayGeometry g;
    double c;
    bool grad;
    gsl_poly_complex_workspace* ws=gsl_poly_complex_workspace_alloc(9);
    ~Trial(){gsl_poly_complex_workspace_free(ws);}
    int calls=0;
    int radial_cells=1;
    bool independent_roots=false;
    std::vector<double> roots(double t){
        ++calls;
        const auto lens=g.lenses();const auto mass=g.masses();
        const Complex e=std::polar(1.,t),s(g.X,g.Y);
        std::vector<double> r;
        auto local=[&](double offset,int zone){
        auto product=[&](int skip){
            Poly p{1.};int degree=0;
            for(int j=0;j<3;j++)if(j!=skip){
                for(int k=++degree;k>=0;k--)
                    p[k]=(k?p[k-1]:Complex{})*std::conj(e)+p[k]*std::conj(offset*e-lens[j]);
            }
            return p;
        };
        Poly d=product(-1),n{};
        for(int k=0;k<5;k++)n[k]=(k?e*d[k-1]:Complex{})+(offset*e-s)*d[k];
        for(int j=0;j<3;j++){auto h=product(j);for(int k=0;k<3;k++)n[k]-=mass[j]*h[k];}
        double p[9]{},z[16];
        for(int i=0;i<5;i++)for(int j=0;j<5;j++)
            p[i+j]+=std::real(n[i]*std::conj(n[j])-g.rho*g.rho*d[i]*std::conj(d[j]));
        int num=8;
        // Beyond the outermost pole plus one unit, total deflection is
        // less than one, so a source image also lies within |y|+rho+1.
        const double upper=2+std::max({std::abs(s)+g.rho,std::abs(lens[0]),std::abs(lens[1]),std::abs(lens[2])});
        RadialIsolator iso;
        bool isolated=false;
        if(!independent_roots && zone<0){
            isolated=iso.solve(p,upper);
            if(isolated){
                num=iso.size;
                for(int j=0;j<num;j++){z[2*j]=iso.root[j];z[2*j+1]=0.;}
            }
        }else if(!independent_roots && !g.domain.count && zone>=0){
            // Only roots in the pole's ownership disk can survive the
            // physical root filter. The local coordinate spans both signs.
            double width=.1000000000001*std::abs(lens[zone]);
            double neg[9];for(int j=0;j<=8;j++)neg[j]=(j%2)?-p[j]:p[j];
            RadialIsolator other;
            isolated=iso.solve(p,width) && other.solve(neg,width) && iso.size+other.size<=8;
            if(isolated){
                num=0;
                for(int j=0;j<iso.size;j++){z[2*num]=iso.root[j];z[2*num+1]=0.;++num;}
                for(int j=0;j<other.size;j++){z[2*num]=-other.root[j];z[2*num+1]=0.;++num;}
            }
        }
        if(!isolated && gsl_poly_complex_solve(p,9,ws,z))throw 1;
        for(int i=0;i<num;i++){
            double x=z[2*i]+offset;if(x<=0||std::abs(z[2*i+1])>1e-6*(1+x))continue;
            for(int k=0;k<5;k++){auto a=evaluate<true>(x,t,g);if(std::abs(a.phi)<1e-10)break;x-=a.phi/a.dR;}
            int owner=-1;
            for(int j=0;j<3;j++)if(std::abs(x*e-lens[j])<.1*std::abs(lens[j]))owner=j;
            if(g.domain.contains(x*e) && owner==zone && x>0 && std::abs(evaluate(x,t,g).phi)<1e-6)r.push_back(x);
        }
        };
        local(0,-1);
        for(int j=0;j<3;j++){
            Complex pole=lens[j]*std::conj(e);
            if(pole.real()>0 && std::abs(pole.imag())<.1*std::abs(lens[j]))local(pole.real(),j);
        }
        std::sort(r.begin(),r.end());if(r.size()%2)throw 2;
        return r;
    }
    std::vector<double> last;
    std::array<double,8> slopes{};
    bool slopes_valid=false;
    bool continue_roots(double t){
        const auto e=std::polar(1.,t), source=Complex(g.X,g.Y);
        auto poles=g.lenses();auto masses=g.masses();std::array<double,8> corrected{};
        std::array<double,8> next_slopes{};
        const bool uniform=!c && !grad;
        for(size_t j=0;j<last.size();j++){
            double x=last[j];
            if(uniform && slopes_valid){
                double dx=slopes[j]*(t-last_angle);
                if(std::abs(dx)<.2*x)x+=dx;
            }
            bool done=false;
            for(int k=0;k<9;k++){
                Complex z=x*e, offset=z-source, shear{};
                for(int i=0;i<3;i++){
                    Complex inv=inverse_conjugate(z-poles[i]),term=masses[i]*inv;
                    offset-=term;shear+=term*inv;
                }
                double slope=std::real(std::conj(offset)*(e+std::conj(e)*shear));
                double residual=std::norm(offset)-g.rho*g.rho;
                if(!(j%2?slope>0:slope<0))return false;
                double dx=residual/(2*slope);
                if(std::abs(dx)<4e-15*(1+x) && std::abs(residual)<1e-7*g.rho*g.rho){
                    if(uniform)next_slopes[j]=-x*std::real(std::conj(offset)*Complex(0,1)*(e-std::conj(e)*shear))/slope;
                    done=true;break;
                }
                x-=dx;if(!(x>0))return false;
            }
            if(!done || !g.domain.contains(x*e) || (j && !(corrected[j-1]<x)))return false;
            corrected[j]=x;
        }
        std::copy_n(corrected.begin(),last.size(),last.begin());
        if(uniform){slopes=next_slopes;slopes_valid=true;}
        return true;
    }
    double last_angle=0.;
    bool advance(double t,int depth){
        if(continue_roots(t)){last_angle=t;return true;}
        double middle=(last_angle+t)/2;
        return depth && middle!=t && middle!=last_angle &&
            advance(middle,depth-1) && advance(t,depth-1);
    }
    std::array<double,9> slice(double t){
        if(!advance(t,3)){
            const auto count=last.size();last=roots(t);slopes_valid=false;
            if(last.size()!=count)throw 5;
            last_angle=t;
        }
        return interval_slice(t,last);
    }
    std::array<double,9> interval_slice(double t,const std::vector<double>& r){std::array<double,9> a{};
        for(size_t i=0;i<r.size();i+=2){
            double l=r[i],h=r[i+1];
            if(evaluate((l+h)/2,t,g).phi<=0)throw 3;
            a[0]+=(1-c)*(h-l)*(h+l)/2;
            if(grad)for(int j=0;j<2;j++){double x=r[i+j];auto v=evaluate<true>(x,t,g);
                for(int k=0;k<8;k++)a[k+1]+=(j?-1.:1.)*(1-c)*x*v.dp[k]/v.dR;}
            if(!c)continue;
            // The second divided difference of |w|^2 factors both radial
            // boundary zeros. No subtraction of nearly equal fluxes at nodes.
            const auto e=std::polar(1.,t);
            const auto lens=g.lenses();const auto mass=g.masses();
            Complex wl=l*e-Complex(g.X,g.Y),wh=h*e-Complex(g.X,g.Y);
            std::array<Complex,3> il,ih,b;
            for(int k=0;k<3;k++){
                b[k]=e*std::conj(lens[k]);
                il[k]=1./(l-b[k]);ih[k]=1./(h-b[k]);
                wl-=mass[k]*e*il[k];wh-=mass[k]*e*ih[k];
            }
            for(const auto& node : radial_nodes(radial_cells)){
                const double dx=(h-l)*node.cosine;
                const double x=l+(h-l)*node.fraction;
                Complex left=e,right=e,second{};
                std::array<Complex,3> inv;
                for(int k=0;k<3;k++){
                    inv[k]=e*inverse_conjugate(std::conj(x-b[k]));
                    Complex term=mass[k]*inv[k];
                    left+=term*il[k];right+=term*ih[k];second-=term*il[k]*ih[k];
                }
                double dd=std::real(std::conj(wl+wh)*second+std::conj(left)*right);
                if(!(dd>0))throw 4;
                double slope=sqrt(dd)/g.rho;
                double weight=c*x*node.weight;
                a[0]+=weight*dx*dx*slope;
                if(grad){
                    const Complex residual=x*e-Complex(g.X,g.Y)-mass[0]*inv[0]-mass[1]*inv[1]-mass[2]*inv[2];
                    const double factor=weight/(slope*g.rho*g.rho);
                    const Complex scaled=factor*std::conj(residual);
                    a[1]+=scaled.real(); a[2]-=scaled.imag();
                    a[3]+=factor*std::norm(residual)/g.rho;
                    a[4]-=std::real(scaled*(inv[0]-inv[1]));
                    a[5]-=std::real(scaled*(inv[0]-inv[2]));
                    a[6]+=std::real(scaled*mass[1]*inv[1]*inv[1]);
                    const Complex third=scaled*mass[2]*inv[2]*inv[2];
                    a[7]+=third.real(); a[8]+=third.imag();
                }
            }
        }
        return a;
    }
};
#include "discovery.hpp"
#include "algebraic_boundary/triple/frame.hpp"
#include "branches.hpp"
#include "escape.hpp"
#include "limb_star.hpp"
// Keep one interior source witness per arc with an extra pair. The
// physical image coordinates are transformed into each candidate chart.
static std::vector<Complex> limb_witnesses(const Geometry& g,unsigned blocked,std::array<int,16>* labels=nullptr,uint64_t fine=~uint64_t(0),LimbAtlas* atlas=nullptr){
    lcbinint::model::TripleLensGeometry lens;lens.masses=g.masses();
    for(int j=0;j<3;j++){auto z=g.lenses()[j];lens.lens_positions[j]={z.real(),z.imag()};}
    lcbinint::magnification::PointSourceMagnifier point;
    constexpr int n=128;std::array<int,n> counts{};
    auto at=[&](double k){auto s=Complex(g.X,g.Y)+std::polar(g.rho*.999999,(k+.219)*2*M_PI/n);
        return point.triple_images(lens,{s.real(),s.imag()});};
    BranchSet previous;bool have_previous=false;
    const auto count_at=[&](int k){
        Complex y=Complex(g.X,g.Y)+std::polar(g.rho*.999999,(k+.219)*2*M_PI/n);
        BranchSet roots;
        if(atlas && have_previous){
            roots=previous;
            int n=roots.cover(y,0);
            if(n>=4){previous=roots;return n;}
        }
        int count=roots.reset(g,y)?roots.cover(y,0):-1;
        if(count<4 && fine!=~uint64_t(0))count=roots.combined_count(g,y);
        if(count>=4){if(atlas){previous=roots;have_previous=true;}return count;}
        auto unit=std::polar(1.,(k+.219)*2*M_PI/n);
        return EscapeTest{g,y,unit}.run()?4:-1;
    };

    for(int k=0;k<n;){
        auto uncertain=[&](int i){return (blocked&(1u<<(i/8))) && (fine&(uint64_t(1)<<(i/2)));};
        if(uncertain(k)){
            int count=-1;
            if(atlas && have_previous){
                Complex y=Complex(g.X,g.Y)+std::polar(g.rho*.999999,(k+.219)*2*M_PI/n);
                count=previous.cover(y,0);
                if(count<4){
                    have_previous=previous.reset(g,y) && (count=previous.cover(y,0))>=4;
                }
            }
            counts[k]=count>=4?count:at(k).size();++k;continue;
        }
        int end=k+1;
        while(end<n && !uncertain(end))++end;
        int count=count_at(fine==~uint64_t(0)?k:(k+end-1)/2);
        if(count>=4){
            std::fill(counts.begin()+k,counts.begin()+end,count);
            if(atlas)std::fill(atlas->counts.begin()+(k+1)/2,atlas->counts.begin()+std::max((k+1)/2,end/2),count);
            if(labels)std::fill(labels->begin()+(k+7)/8,labels->begin()+std::max((k+7)/8,end/8),count);
        }
        else if(!blocked)return {};
        else for(int j=k;j<end;j++)counts[j]=at(j).size();
        k=end;
    }
    int start=std::min_element(counts.begin(),counts.end())-counts.begin();
    std::vector<Complex> result;
    for(int i=1;i<n;){
        int j=i+1;while(j<n && counts[(start+j)%n]==counts[(start+i)%n])++j;
        if(counts[(start+i)%n]>counts[start]){
            for(const auto& im:at(start+.5*(i+j-1)))result.emplace_back(im.position.x,im.position.y);
        }
        i=j;
    }
    return result;
}
// High Legendre moments from the same Gauss nodes flag unresolved
// structure in flux or any tangent before contributions cancel in the sum.
struct PanelWeights {
    std::array<std::array<double,2>,16> tail{};
    PanelWeights(){
        for(int slot=0;slot<16;slot++){
            int j=slot<8?7-slot:slot-8;
            double x=(slot<8?-1.:1.)*Rule::abscissa()[j],pm=1.,pn=x;
            for(int degree=2;degree<=15;degree++){
                double next=((2*degree-1)*x*pn-(degree-1)*pm)/degree;
                pm=pn;pn=next;if(degree>=14)tail[slot][degree-14]=pn;
            }
        }
    }
};
template<int Components>
static std::array<double,Components> limb_panel(Trial& trial,double lo,double span,
        double begin,double end,int depth){
    static const PanelWeights basis;
    std::array<double,Components> value{},even{},odd{},magnitude{};
    const double half=(end-begin)*.5,mid=begin+half;
    for(int slot=0;slot<16;slot++){
        int j=slot<8?7-slot:slot-8;double sign=slot<8?-1.:1.;
        double u=mid+half*sign*Rule::abscissa()[j];
        double t=lo+span*.5*(1+sin(u));
        double w=span*.5*half*cos(u)*Rule::weights()[j];
        auto node=trial.slice(t);
        for(int k=0;k<Components;k++){
            double v=w*node[k];value[k]+=v;magnitude[k]+=std::abs(v);
            even[k]+=basis.tail[slot][0]*v;odd[k]+=basis.tail[slot][1]*v;
        }
    }
    bool split=false;
    double floor=trial.g.rho*trial.g.rho*span*half;
    for(int k=0;k<Components;k++)if(std::max(std::abs(even[k]),std::abs(odd[k]))>
        2e-5*(magnitude[k]+floor))split=true;
    if(split && depth<(Components==1 && !trial.grad && !trial.c ? 9 : 3)){
        auto left=limb_panel<Components>(trial,lo,span,begin,mid,depth+1);
        auto right=limb_panel<Components>(trial,lo,span,mid,end,depth+1);
        for(int k=0;k<Components;k++)value[k]=left[k]+right[k];
    }
    return value;
}
static int chart_integral(double* params,double c,int grad,int scans,double* hints,int nh,double* out,const std::vector<Complex>& witnesses,const Domain& domain={},const std::array<int,16>* labels=nullptr,double rotation=0.,LimbAtlas* atlas=nullptr,Complex primary={},Complex unit={1,0}){
 try{
    Trial trial{{params[0],params[1],params[2],params[3],params[4],params[5],params[6],params[7]},c,bool(grad)};
    trial.independent_roots=nh==2;
    trial.radial_cells=scans>64?8:scans>32?4:1;
    if(hints && nh==2){
        trial.g.origin={hints[0],hints[1]};
        trial.g.X-=hints[0];trial.g.Y-=hints[1];
    }
    trial.g.domain=domain;
    int largest,center;
    bool reuse_domain=domain.count && atlas && atlas->samples;
    auto cuts=cuts_from_limb(trial.g,reuse_domain?atlas->samples:scans,largest,center,nullptr,labels,rotation,atlas,primary,unit);
    for(auto z:witnesses)if(auto ev=solve_event(trial.g,z)){
        double t=ev->angle<0?ev->angle+2*M_PI:ev->angle;
        if(std::none_of(cuts.begin(),cuts.end(),[&](double a){return std::abs(a-t)<1e-12;}))cuts.push_back(t);
    }
    std::sort(cuts.begin(),cuts.end());
    if((nh==2 || scans==48) && !reuse_domain){
        // Continue tangencies of neighboring source disks to this radius.
        // Extra image pairs on a grazing limb occupy a wider arc there.
        for(double scale:{1.08,.94,1.35}){
            auto enlarged=trial.g;enlarged.rho*=scale;
            int max_count,centre_count;std::vector<Complex> seeds;
            cuts_from_limb(enlarged,32,max_count,centre_count,&seeds);
            for(auto z:seeds)for(int k=1;k<=8;k++){
                enlarged.rho=trial.g.rho*(scale+(1-scale)*k/8.);
                auto v=solve_event(enlarged,z);if(!v || !domain.contains(std::polar(v->radius,v->angle)))break;
                z=std::polar(v->radius,v->angle);
                if(k==8){double t=v->angle<0?v->angle+2*M_PI:v->angle;
                    if(std::none_of(cuts.begin(),cuts.end(),[&](double a){return std::abs(a-t)<1e-12;}))cuts.push_back(t);}
            }
        }
        std::sort(cuts.begin(),cuts.end());
    }
    out[9]=cuts.size()-2;out[10]=largest;out[11]=center;
    for(int pass=0;pass<4;pass++){
        std::vector<double> extra;
        for(size_t j=1;j<cuts.size();j++){
            double lo=cuts[j-1],hi=cuts[j];
            for(double u:{.25,.75}){
                double t=lo+(hi-lo)*u;auto e=std::polar(1.,t);
                for(double r:trial.roots(t)){
                    auto event=solve_event(trial.g,r*e);if(!event || !domain.contains(std::polar(event->radius,event->angle)))continue;
                    double v=event->angle<0?event->angle+2*M_PI:event->angle;
                    // Converged double roots have sub-picoradian coordinate jitter.
                    auto nearby=[&](double a){return std::abs(v-a)<1e-12;};
                    if(std::none_of(cuts.begin(),cuts.end(),nearby) &&
                       std::none_of(extra.begin(),extra.end(),nearby))extra.push_back(v);
                }
            }
        }
        if(extra.empty())break;
        cuts.insert(cuts.end(),extra.begin(),extra.end());std::sort(cuts.begin(),cuts.end());
        if(pass==3)throw 6;
    }
    out[9]=cuts.size()-2;
    // Across an isolated simple radial tangency exactly two endpoints
    // appear or disappear. The artificial zero-angle seam changes none.
    // Reject unresolved coincidences as well as incomplete event lists.
    if((cuts.size()-2)%2)throw 8;
    int first_count=-1,previous_count=-1;
    for(size_t i=1;i<cuts.size();i++){
        double lo=cuts[i-1],hi=cuts[i],span=hi-lo;
        trial.last_angle=(lo+hi)/2;trial.last=trial.roots(trial.last_angle);trial.slopes_valid=false;
        int count=static_cast<int>(trial.last.size());
        if(i==1)first_count=count;
        else if(std::abs(count-previous_count)!=2)throw 8;
        previous_count=count;
        if(i+1==cuts.size() && count!=first_count)throw 8;
        for(auto z:witnesses){
            double t=std::arg(z);if(t<0)t+=2*M_PI;if(t<lo || t>=hi)continue;
            auto endpoints=trial.roots(t);if(endpoints.size()!=trial.last.size())throw 10;
            double r=std::abs(z),pad=32*std::numeric_limits<double>::epsilon()*(1+r);
            bool inside=false;
            for(size_t k=0;k<endpoints.size();k+=2)inside|=r>=endpoints[k]-pad && r<=endpoints[k+1]+pad;
            if(!inside)throw 10;
        }
        if(trial.last.empty())continue;
        int cells=std::max(scans>64?16:scans>32?8:1,int(ceil(span/(scans>32?.04:.10))));
        if(domain.count){cells=scans>64?12:6;trial.radial_cells=scans>64?4:2;}
        if(!grad && !c && !domain.count && nh!=2){
            if(scans<=16)cells=std::max(1,int(ceil(span/1.0)));
            for(int cell=0;cell<cells;cell++){
                auto v=limb_panel<1>(trial,lo,span,M_PI*(double(cell)/cells-.5),
                    M_PI*(double(cell+1)/cells-.5),0);
                out[0]+=v[0];
            }
            continue;
        }
        if(grad && c && !domain.count){
            for(int cell=0;cell<cells;cell++){
                auto v=limb_panel<9>(trial,lo,span,M_PI*(double(cell)/cells-.5),
                        M_PI*(double(cell+1)/cells-.5),0);
                for(int k=0;k<9;k++)out[k]+=v[k];
            }
            continue;
        }
        for(int k=0;k<cells;k++)for(int slot=0;slot<16;slot++){
            int j=slot<8?7-slot:slot-8;double sign=slot<8?-1.:1.;
            double u=M_PI*((k+(1+sign*Rule::abscissa()[j])/2)/cells-.5);
            double t=lo+span*(1+sin(u))/2,w=span*M_PI/(4*cells)*cos(u)*Rule::weights()[j];
            auto a=trial.slice(t);for(int m=0;m<9;m++)out[m]+=w*a[m];
        }
    }
    for(int k=0;k<9;k++)out[k]/=M_PI*params[2]*params[2]*(1-c/3);
    if(grad)out[3]-=2*out[0]/params[2];
    return trial.calls;
 }catch(int i){return -i;}catch(...){return -9;}
}

// A second origin moves near-pole rays and the angular tangencies. Check
// both the integral and its pullback to the original physical coordinates.
static thread_local std::array<int,8> diagnostic;
extern "C" void diagnostics(int* dest){std::copy(diagnostic.begin(),diagnostic.end(),dest);}
                static std::array<double,5> public_lens(const Geometry& g,const std::array<double,12>& v){
                    const double m0=1-g.m1-g.m2,q=g.m1/m0,q2=g.m2/m0;
                    const double s2=std::hypot(g.bx,g.by);
                    return std::array<double,5>{
                        v[6]+g.m1/(1-g.m2)*v[1],
                        g.a/((1+q)*(1+q))*v[1]+m0*m0*((1+q2)*v[4]-q2*v[5]),
                        m0*m0*((1+q)*v[5]-q*v[4]),
                        (g.bx*v[7]+g.by*v[8])/s2,
                        g.bx*v[8]-g.by*v[7]};
                }
static int try_disks(double*,double,int,double*,int,const std::vector<Complex>* = nullptr,LimbAtlas* atlas=nullptr);
static int checked_general(double* p,double c,int grad,int samples,double*,int,double* out){
    diagnostic={};
    Geometry g{p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7]};
    std::array<std::array<double,12>,30> results{};
    std::array<bool,30> ok{};
    int solves=0;
    auto lenses=g.lenses();auto masses=g.masses();
    CriticalCover cover{g};unsigned blocked=cover.scan();
    uint64_t fine=~uint64_t(0);
    if(blocked && !c && !grad){
        uint64_t wanted=0;
        for(int j=0;j<16;j++)if(blocked&(1u<<j))wanted|=uint64_t(15)<<(4*j);
        CriticalGrid<64> refined{g};fine=refined.scan(wanted);
        if(!fine)blocked=0;
    }
    if(!blocked && !grad && !c){
        if(int work=star_area(g,32,out)){diagnostic[2]=-3000;return work;}
        if(int work=star_area(g,64,out)){diagnostic[2]=-3000;return work;}
    }
    std::array<int,16> labels{};
    LimbAtlas atlas;
    const auto known=limb_witnesses(g,blocked,&labels,fine,(!c && !grad)?&atlas:nullptr);
    // When the original charts disagree only in quadrature, refine those
    // charts first. If two or more could not resolve the geometry, try
    // inexpensive displaced origins before expensive fine quadratures.
    std::array<int,30> sequence{};
    for(int j=0;j<30;j++)sequence[j]=j;
    if(!c && !grad && !known.empty()){
        // Use the better scaled primary masses for the first independent charts.
        std::stable_sort(sequence.begin(),sequence.begin()+3,
            [&](int i,int j){return masses[i]>masses[j];});
    }
    bool tried_split=false;
    for(int pass=0;pass<30;pass++){
        if((pass==3 && !tried_split) || pass==9){int split=try_disks(p,c,grad,out,pass==3?1:2,&known,(!grad && !c)?&atlas:nullptr);if(split>0)return split;}
        if(c!=0. && pass==3 && std::count(ok.begin(),ok.begin()+3,true)<2){
            sequence={0,1,2,18,19,20,21,22,23,24,25,26,27,28,29,
                      3,4,5,6,7,8,9,10,11,12,13,14,15,16,17};
        }
        int attempt=sequence[pass];
        int start=attempt%3;
        std::array<int,3> order{start,(start+1)%3,(start+2)%3};
        auto frame=primary_frame<true>({lenses[order[0]],lenses[order[1]],lenses[order[2]]},
            Complex(g.X,g.Y),g.rho,masses[order[1]],masses[order[2]]);
        auto f=frame.geometry;double args[]={f.X,f.Y,f.rho,f.m1,f.m2,f.a,f.bx,f.by};
        auto& row=results[attempt];
        double offset[2]{};
        if(attempt>=6){
            double phase=(attempt/3)*2.399963229728653;
            double distance=attempt<9?.37:attempt<12?.9:attempt<15?.18:.64;
            offset[0]=distance*cos(phase);offset[1]=distance*sin(phase);
        }
        if(attempt>=18){
            // Resolve small near-pole branches in a nearby polar chart.
            // Scale the displacement to the lens-source geometry.
            double distance=std::clamp(std::sqrt(g.rho),.002,.1)*std::min({1.,f.a,std::hypot(f.bx,f.by)});
            double phase=attempt<21?1.19:attempt<24?-2.13:attempt<27?.73:2.84;
            offset[0]=distance*cos(phase);offset[1]=distance*sin(phase);
        }
        Complex unit=std::conj(lenses[order[1]]-lenses[start])/f.a;
        std::vector<Complex> witnesses;
        for(auto z:known)witnesses.push_back((z-lenses[start])*unit-Complex(offset[0],offset[1]));
        int work=chart_integral(args,c,grad,attempt>=24?48:attempt>=18?2*samples:attempt>=12?8*samples:attempt>=3?4*samples:samples,offset,attempt>=6?2:0,row.data(),witnesses,{},(!grad && !c && attempt<6)?&labels:nullptr,std::arg(unit),(!grad && !c && attempt<3)?&atlas:nullptr,lenses[start],unit);
        if(pass==1 && !grad && !c && (work<=0 || !ok[sequence[0]])){
            tried_split=true;
            int split=try_disks(p,c,grad,out,1,&known,&atlas);
            if(split>0)return split;
        }
        if(work<=0 && !grad && !c && attempt<3 && pass>0){
            row={};
            work=chart_integral(args,c,grad,samples,offset,0,row.data(),witnesses,{},&labels,std::arg(unit));
        }
        if(attempt<6)diagnostic[attempt]=work;
        if(work<=0 || !std::all_of(row.begin(),row.begin()+(grad?9:1),[](double x){return std::isfinite(x);}))continue;
        solves+=work;
        if(grad){
            std::array<double,8> local;std::copy_n(row.begin()+1,8,local.begin());
            auto physical=unpermute_physical_gradient(frame.pullback(local),order);
            int columns[]={0,1,2,3,4,7,9,10};
            for(int i=0;i<8;i++)row[i+1]=physical[columns[i]];
        }
        ok[attempt]=true;
        for(int prev=0;prev<pass;prev++){int other=sequence[prev];
            if(!ok[other] || (other%3==start && ((other<6 && attempt<6) || other/3==attempt/3)))continue;
            auto& ref=results[other];
            if(std::abs(row[0]-ref[0])>1e-6*std::max(1.,std::abs(ref[0]))){diagnostic[6]++;continue;}
            bool consistent=true;
            if(grad)for(int j=1;j<=8;j++)if(!(std::abs(row[j]-ref[j])<=1e-3*std::max(1.,std::abs(ref[j]))))consistent=false;
            // VBM's source is fixed in the binary COM frame. A change of
            // separation translates that source in the primary frame.
            // Individually accurate components can cancel in this pullback.
            if(grad && consistent){
                auto x=public_lens(g,row),y=public_lens(g,ref);
                for(int j=0;j<5;j++)if(!(std::abs(x[j]-y[j])<=1e-3*std::max(c ? .03 : 1.,std::abs(y[j]))))consistent=false;
            }
            if(!consistent)diagnostic[7]++;
            if(consistent){std::copy(ref.begin(),ref.end(),out);return solves;}
        }
    }
    return -7;
}
extern "C" int scan_limb(double* p,int n,double* arr){
    RayGeometry g{{p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7]},{}};
    lcbinint::model::TripleLensGeometry lens;lens.masses=g.masses();
    for(int j=0;j<3;j++){auto z=g.lenses()[j];lens.lens_positions[j]={z.real(),z.imag()};}
    lcbinint::magnification::PointSourceMagnifier point;
    for(int k=0;k<n;k++){auto s=Complex(g.X,g.Y)+std::polar(g.rho,k*2*M_PI/n);
        auto imgs=point.triple_images(lens,{s.real(),s.imag()});arr[k]=imgs.size();
    }return 0;
}
#include "pole.hpp"
#include "annulus.hpp"
static int disk_trial_impl(double* p,double c,int grad,int phase,int allow_general,double* out,const std::vector<Complex>* known,LimbAtlas* atlas){
    try{
        Geometry g{p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7]};
        Domain d;
        auto mass=g.masses();auto lenses=g.lenses();
        int main=int(std::max_element(mass.begin(),mass.end())-mass.begin());
        int work=0;
        // Prefer the reference lens which leaves the fewest interacting
        // poles. Retain the most massive one in the case of a tie.
        std::array<int,3> priority{0,1,2};
        std::stable_sort(priority.begin(),priority.end(),[&](int i,int j){return mass[i]>mass[j];});
        for(int candidate:priority){
            auto proposal=separate(g,candidate);
            if(proposal.count>d.count){d=proposal;main=candidate;}
        }
        if(!d.count || (allow_general<2 && d.count!=2) || (allow_general==2 && d.count==2))return -21;
        auto integrate_poles=[&](Domain& useful){
            for(int j=0;j<d.count;j++){
                int k=0;while(k<3 && lenses[k]!=d.center[j])++k;
                std::array<double,9> small{};
                if(k<3 && pole_integral(g,k,d.radius[j],c,grad,phase,small.data())){
                    useful.center[useful.count]=d.center[j];useful.radius[useful.count++]=d.radius[j];
                    for(int m=0;m<9;m++)out[m]+=small[m];
                }
            }
        };
        if(allow_general){
            Domain useful;integrate_poles(useful);if(!useful.count)return -21;d=useful;
        }
        {
            int idx=main;
            std::array<int,3> order{idx,(idx+1)%3,(idx+2)%3};
            auto frame=primary_frame<true>({lenses[idx],lenses[order[1]],lenses[order[2]]},Complex(g.X,g.Y),g.rho,mass[order[1]],mass[order[2]]);
            auto f=frame.geometry;double params[]={f.X,f.Y,f.rho,f.m1,f.m2,f.a,f.bx,f.by};
            Complex unit=std::conj(lenses[order[1]]-lenses[idx])/f.a;
            // Bound the auxiliary origin displacement by its distance to the
            // small pole image. In the main domain use the Einstein radius.
            double scale=std::min(g.rho,std::sqrt(mass[idx]));
            double radii[]={0.,.11,.25,.045,.42,.07,.18,.01};
            Complex offset=std::polar(radii[phase%8]*scale,phase*2.399963);
            double hint[]={offset.real(),offset.imag()};
            Domain local=d;
            for(int k=0;k<local.count;k++)local.center[k]=(d.center[k]-lenses[idx])*unit-offset;

            std::array<double,12> row{};
            Trial trial{{f.X-offset.real(),f.Y-offset.imag(),f.rho,f.m1,f.m2,f.a,f.bx,f.by},c,bool(grad)};
            trial.g.origin=offset;trial.g.domain=local;trial.radial_cells=phase%2?4:2;
            Annulus ann{trial};
            int ret=0;
            if(ann.prepare(std::abs(offset)))ret=ann.integrate(phase,row.data());
            else{
                if(!allow_general)return -21;
                if(phase%2)offset=std::polar(.09*std::min(1.,std::sqrt(mass[idx])),2.399963);
                local=d;
                for(int k=0;k<local.count;k++)local.center[k]=(d.center[k]-lenses[idx])*unit-offset;
                std::vector<Complex> witnesses;
                const auto fresh=known ? std::vector<Complex>{} : limb_witnesses(g,CriticalCover{g}.scan());
                for(auto z:(known ? *known : fresh))if(d.contains(z))witnesses.push_back((z-lenses[idx])*unit-offset);
                hint[0]=offset.real();hint[1]=offset.imag();
                if(atlas && atlas->samples){
                    Complex primary=lenses[idx]+offset*std::conj(unit);
                    ret=chart_integral(params,c,grad,(phase%2?96:64),hint,phase%2?2:0,row.data(),
                        witnesses,local,nullptr,std::arg(unit),atlas,primary,unit);
                    if(ret<=0)row={};
                }
                if(ret<=0)ret=chart_integral(params,c,grad,(phase%2?96:64),hint,phase%2?2:0,row.data(),witnesses,local);
            }
            if(ret<0)return ret-100;
            if(!allow_general){
                Domain useful;integrate_poles(useful);if(useful.count!=d.count)return -21;
            }
            out[0]+=row[0];work+=ret;
            std::array<double,8> loc;std::copy_n(row.begin()+1,8,loc.begin());
            auto dp=unpermute_physical_gradient(frame.pullback(loc),order);
            int cols[]={0,1,2,3,4,7,9,10};for(int j=0;j<8;j++)out[1+j]+=dp[cols[j]];
        }return work;
    }catch(int code){return -code;}catch(...){return -90;}
}

extern "C" int disk_trial(double* p,double c,int grad,int phase,double*,int general,double* out){
    return disk_trial_impl(p,c,grad,phase,general,out,nullptr,nullptr);
}

static int try_disks(double* p,double c,int grad,double* out,int general,const std::vector<Complex>* known,LimbAtlas* atlas){
    std::array<double,12> a{},b{};
    int first=disk_trial_impl(p,c,grad,0,general,a.data(),known,atlas);
    if(first>0){
        int second=disk_trial_impl(p,c,grad,1,general,b.data(),known,atlas);
        bool ok=second>0;
        auto close=[](double x,double y,double tol){return std::isfinite(x)&&std::isfinite(y)&&std::abs(x-y)<=tol*std::max(1.,std::abs(y));};
        ok=ok && close(a[0],b[0],1e-6);
        if(ok && grad){
            for(int k=1;k<9;k++)ok=ok && close(a[k],b[k],1e-3);
            Geometry g{p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7]};
            auto x=public_lens(g,a),y=public_lens(g,b);
            for(int k=0;k<5;k++)ok=ok && close(x[k],y[k],1e-3);
        }
        if(ok){std::copy(b.begin(),b.end(),out);diagnostic={};diagnostic[0]=first;diagnostic[1]=second;diagnostic[2]=-1000;return first+second;}
    }
    return -21;
}
extern "C" int verified(double* p,double c,int grad,int samples,double* hint,int nh,double* out){
    if(!(p[2]>0))return -26;
    try{
        int work=try_disks(p,c,grad,out,false);
        return work>0?work:checked_general(p,c,grad,samples,hint,nh,out);
    }catch(const std::exception&){return -90;}
}
