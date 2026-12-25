#include "astrometry.hpp"
#include "binary_caustic_tree.hpp"
#include "uniform_ray_experiment.hpp"

namespace lcbinint::astrometry {
namespace {
using namespace ray_experiment;
// For small sources the radius derivative amplifies the estimated
// uncertainty in the radial area by O(1/rho). On tight panels evaluate
// the residual at the actual double roots with an extended precision map.
double checked_area_error(const Solver& solver,const Solver::Anchor& anchor,double theta) {
    using Real=long double;
    using Complex=std::complex<Real>;
    const Complex e=std::polar(1.L,Real(theta)),source(solver.X,solver.Y);
    const Real m=solver.m,rho=solver.rho;
    Real error=0;
    for(int i=0;i<anchor.count;++i) {
        const Real r=anchor.radii[i];
        const Complex h=r-Real(solver.a)*e,secondary=(1-m)*e/h;
        const Complex g=(r-m/r)*e-secondary-source;
        const Complex dr=(1+m/(r*r))*e+secondary/h;
        const Real slope=std::abs(std::real(std::conj(g)*dr));
        const Real noise=16*std::numeric_limits<Real>::epsilon()*
            (1+r+m/r+std::abs(source)+std::abs(secondary));
        const Real residual=std::abs(std::norm(g)-rho*rho)+noise*(2*rho+noise);
        error+=2*r*residual/slope+8*std::numeric_limits<double>::epsilon()*r*(1+r);
    }
    return double(error);
}

template<int N>
Packet<N> sector(Solver& solver,double begin,double end,Motion left,Motion right,
                 double limb,double tol,Work& work,bool isolated) {
    const double width=end-begin,rho=solver.rho;
    const double scale=.5*width/(pi*rho*rho*(1.-limb/3.));
    // An isolated pair has two different endpoint weights. Its limb
    // contribution is projected separately before angular integration.
    auto sample=[&](double f,double sine,Packet<N>* separate) {
        const double theta=begin+width*f;
        const Z direction=std::polar(1.,theta);
        Motion motion{};
        if constexpr(N)for(int j=0;j<N;++j)motion[j]=left[j]+f*(right[j]-left[j]);
        std::array<Solver::RadialPoint,6> points;
        auto& anchor=solver.intersections<(N!=0)>(theta,direction,points);
        Vec first{};
        Vec flux=solver.sample_at_roots<(N!=0),false,true>(
            direction,motion,tol,anchor,points.data(),&first);
        const double weight=scale*sine;
        Packet<N> p;
        // Transport the moving sector and rotate its first moment.
        auto project=[&](Packet<N>& packet,const double* flux,const double* first,double factor) {
            packet.set(0,factor*flux[0],factor*direction*first[0]);
            for(int j=1;j<=N;++j) {
                const double stretch=(right[j-1]-left[j-1])/width-(j==3?2/rho:0.);
                packet.error[3*j]+=std::abs(stretch)*packet.error[0];
                packet.error[3*j+1]+=(std::abs(stretch)+std::abs(motion[j-1]))*packet.error[1];
                packet.error[3*j+2]=packet.error[3*j+1];
                packet.set(j,factor*(flux[j]+stretch*flux[0]),
                           factor*direction*(first[j]+Z(stretch,motion[j-1])*first[0]));
            }
        };
        if(tol<=.01*1.e-5)solver.radial_area_error=checked_area_error(solver,anchor,theta);
        p.error[0]=weight*solver.radial_area_error;
        p.error[1]=p.error[2]=p.error[0]*anchor.radii[anchor.count-1];
        for(int j=0;j<=N;++j) {
            first[j]*=1.-limb;
            flux[j]*=1.-limb;
        }
        if(limb!=0.)for(int k=0;k<anchor.count;k+=2) {
            const linear_limb::RadialPair pair(anchor.radii[k],anchor.radii[k+1],
                direction,solver.a,solver.m,solver.q,rho,solver.X,solver.Y);
            const auto v=pair.integrate<(N!=0),true>(motion,tol*.125);
            auto& term=separate?*separate:p;
            const double factor=limb*(separate?scale:weight);
            for(int j=0;j<=N;++j) {
                if(!separate) {
                    flux[j]+=limb*v.integral[j];
                    first[j]+=limb*v.integral[N+1+j];
                }
                term.error[3*j]+=factor*v.error[j];
                term.error[3*j+1]+=factor*v.error[N+1+j];
                term.error[3*j+2]=term.error[3*j+1];
            }
            if(separate)project(term,v.integral.data(),v.integral.data()+N+1,factor);
        }
        project(p,flux.data(),first.data(),weight);
        return p;
    };
    if(isolated) {
        // At each physical fold the uniform chord vanishes like sin(t)
        // and the limb term like sin(t)^2. Reuse the same interior rays
        // as the photometric rule, with all first moments and tangents.
        constexpr int limit=32;
        struct Node { double fraction,sine; };
        static const auto nodes=[] {
            std::array<Node,limit> table{};
            for(int i=1;i<limit;++i) {
                const double t=pi*i/limit;
                table[i]={.5*(1.-std::cos(t)),std::sin(t)};
            }
            return table;
        }();
        linear_limb::IsolatedRule<limit,(N!=0),3*(N+1)> weighted;
        Packet<N> sum,previous;
        std::array<double,3*(N+1)> last{};
        const auto seed=solver.anchors[0];
        for(int n=2;n<=limit;n*=2) {
            for(int i=1;i<n;i+=2) {
                work.count();
                Packet<N> part;
                const int index=i*(limit/n);
                sum.add(sample(nodes[index].fraction,nodes[index].sine,&part));
                if(limb)weighted.nodes[index]={part.v,part.error};
            }
            Packet<N> value;
            value.add(sum,pi/n);
            if(limb) {
                auto node=weighted.sum(n);
                value.add(Packet<N>{node.integral,node.error},pi/n);
            }
            bool done=n>=8;
            for(size_t j=0;j<value.v.size();++j) {
                const double defect=std::abs(value[j]-previous[j]);
                const double budget=tol*(.001+pi/2+std::abs(value[j]));
                if(!(defect<=budget && (last[j]<=budget || defect<=.25*last[j])))done=false;
                last[j]=defect;
                value.error[j]+=4*defect;
            }
            if(done)return value;
            previous=value;
        }
        // Retry difficult sectors with the general adaptive rule.
        solver.anchors[0]=seed;
        solver.anchor_count=solver.next_anchor=1;
    }
    return integrate<N>([&](double t) {
        return sample(.5*(1.-std::cos(t)),std::sin(t),nullptr);
    },tol,work);
}
}

template<int N> Packet<N> binary_disk(const double* x,double limb,double tol,Work& work) {
    // Canonical COM coordinates. The main pole is at -s*q/(1+q).
    const double rho=x[2],q=x[3],s=x[4];
    Solver solver(s,1./q,rho,x[0],x[1]);
    work.method=Method::angular;
    std::vector<int> counts;
    std::vector<double> cuts;
    for(int pass=std::abs(x[1])==rho?2:0;pass<3;++pass) {
        solver.contact_motion.clear();solver.contact_radii.clear();counts.clear();
        try {
            cuts=pass==2 ? solver.exact_cuts<(N!=0),true>(&counts)
                         : solver.filtered_cuts<(N!=0)>(pass==1,counts);
            break;
        } catch(const std::runtime_error&) {
            if(pass==2)throw;
        }
    }
    if(counts.empty() || counts.size()+1!=cuts.size() || counts.front()!=counts.back())
        throw std::runtime_error("incomplete astrometric sector cover");
    const bool merge=cuts.size()>2 && counts.front()>0;
    Packet<N> total;
    for(size_t j=merge?2:1;j<cuts.size();++j) {
        const int count=counts[j-1];
        if(!count)continue;
        if(count<0 || count>6 || count%2)throw std::runtime_error("invalid ray multiplicity");
        const bool wrap=merge && j+1==cuts.size();
        const double begin=cuts[j-1],stop=wrap?cuts[1]:cuts[j],end=stop+(wrap?2*pi:0.);
        const bool has_left=j>1,has_right=wrap || j+1<cuts.size();
        const double a=has_left ? solver.contact_radii.at(begin) : 0.;
        const double b=has_right ? solver.contact_radii.at(stop) : 0.;
        solver.anchor_count=solver.next_anchor=1;
        solver.anchors[0]=solver.sector_anchor(.5*(begin+end),count,a,b);
        Motion left{},right{};
        if constexpr(N) {
            if(has_left)left=solver.contact_motion.at(begin);
            if(has_right)right=solver.contact_motion.at(stop);
        }
        const bool isolated=count==2 && has_left && has_right &&
            counts[j-2]==0 && counts[wrap?1:j]==0;
        total.add(sector<N>(solver,begin,end,left,right,limb,tol,work,isolated));
    }
    normalize(total);
    total[1]-=s*q/(1.+q);
    if constexpr(N) {
        for(int k=12;k<15;++k) {
            total[k]=-total[k]/q/q;
            total.error[k]=total.error[k]/q/q;
        }
        total[13]-=s/((1.+q)*(1.+q));
        total[16]-=q/(1.+q);
        auto& tree=magnification::detail::angular_binary_caustic_trees().exact;
        const double gap=1.e-6*rho;
        work.regular=tree.clearance(s,q,{x[0],x[1]},rho,0.)>rho ||
            tree.clearance(s,q,{x[0],x[1]},gap,0.,rho)>gap;
    }
    return total;
}
template Packet<0> binary_disk(const double*,double,double,Work&);
template Packet<5> binary_disk(const double*,double,double,Work&);
} // namespace lcbinint::astrometry
