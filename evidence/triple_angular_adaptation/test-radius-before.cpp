#include "lcbinint/magnification/algebraic_boundary/triple/radius_terms.hpp"
#include <iostream>
using namespace lcbinint::algebraic_boundary::triple;
void check(bool ok,const char* s){if(!ok)throw std::runtime_error(s);}
int main() {
    Geometry p{.1,.15,.15,.2,.08,1.,-.4,.6};
    double Geometry::* members[]={&Geometry::X,&Geometry::Y,&Geometry::rho,
        &Geometry::m1,&Geometry::m2,&Geometry::a,&Geometry::bx,&Geometry::by};
    int occupied=0;
    for(double R:{.82,.89,.93,1.04,1.115,1.19}) {
        RadiusWorkspace<> value;
        RadiusWorkspace<true> gradient;
        check(value.initialize(R,p) && gradient.initialize(R,p),"topology");
        check(value.refine(4) && gradient.refine(4),"coarse integral");
        auto evaluations=value.value_evaluations;
        check(value.refine(7) && gradient.refine(7),"fine integral");
        check(value.value_evaluations>=evaluations,"monotone work");
        check(value.gradient_evaluations==0,"value path no gradient work");
        check(value.reused_samples>0 || value.topology.arcs.empty(),"nested sample reuse");
        check(value.value_evaluations==value.topology.arcs.size()*127,"each node evaluated once");
        check(value.result().f0==gradient.result().f0 && value.result().fh==gradient.result().fh,"value gradient parity");
        if(value.topology.arcs.empty())continue;
        ++occupied;
        // Independent composite midpoint quadrature on the angular arcs.
        double reference=0;
        for(auto arc:value.topology.arcs) {
            const int n=65536;const double h=(arc.hi-arc.lo)/n;
            for(int j=0;j<n;++j)
                reference+=R*h*std::sqrt(std::max(0.,evaluate(R,arc.lo+(j+.5)*h,p).phi));
        }
        check(std::abs(reference-value.result().fh)<2e-7,"independent limb integral");
        for(int j=0;j<8;++j)for(double h:{1e-5,3e-6}) {
            auto plus=p,minus=p;plus.*members[j]+=h;minus.*members[j]-=h;
            RadiusWorkspace<> vp,vm;
            check(vp.initialize(R,plus) && vm.initialize(R,minus),"perturbed topology");
            check(vp.refine(7) && vm.refine(7),"perturbed integral");
            const double df0=(vp.result().f0-vm.result().f0)/(2*h);
            const double dfh=(vp.result().fh-vm.result().fh)/(2*h);
            if(std::abs(df0-gradient.result().df0[j])>3e-4*(1+std::abs(df0)) ||
               std::abs(dfh-gradient.result().dfh[j])>3e-4*(1+std::abs(dfh))) {
                std::cerr<<R<<" "<<j<<" "<<h<<" df0 "<<df0<<" "<<gradient.result().df0[j]
                         <<" dfh "<<dfh<<" "<<gradient.result().dfh[j]<<"\n";
                return 1;
            }
        }
        auto count=value.value_evaluations;
        check(value.refine(6) && value.value_evaluations==count,"lower refinement reuses result");
    }
    check(occupied>=2,"occupied cases");
    // Full-circle geometry: fixed artificial endpoints have zero derivative.
    Geometry full{.01,.02,5.,.2,.08,1.,-.4,.6};
    RadiusWorkspace<true> circle;
    check(circle.initialize(1.2,full) && circle.refine(7),"full circle");
    check(circle.topology.roots.empty() && circle.topology.arcs.size()==1,"full circle classification");
    check(std::abs(circle.result().f0-1.2*2*std::acos(-1.))<1e-14,"full circle area term");
    for(double d:circle.result().df0)check(d==0,"fixed full-circle endpoints");
    std::cout<<"PASS: retained nested angular integration and 8 derivatives at two steps; occupied="<<occupied<<"\n";
}
