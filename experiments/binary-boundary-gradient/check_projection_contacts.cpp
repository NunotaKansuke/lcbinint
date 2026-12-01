// Native contact reporter for the independent rational oracle. The
// intrinsic solver takes the COM source and adds the ray-origin offset.
#include "lcbinint/magnification/uniform_ray_experiment.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>

// Compare the finite error estimates with a different polar origin,
// exact contact isolation, and tighter quadrature on that origin.
void check_errors(double s,double q,double rho,double x,double y,double limb) {
    using lcbinint::ray_experiment::Solver;
    Solver direct(s,q,rho,x,y),reference(s,1./q,rho,-x,-y);
    direct.limb_c=reference.limb_c=limb;
    const auto value=direct.try_integrate<false>({},1e-6,false,true,true);
    if(!value || !direct.support_complete)throw std::runtime_error("incomplete value");
    const double value_error=direct.integration_error[0];
    const auto gradient=direct.try_integrate({},1e-6,false,true,true);
    if(!gradient || !direct.support_complete)throw std::runtime_error("incomplete gradient");
    const auto errors=direct.integration_error;
    const auto fine=reference.try_integrate({},1e-8,true);
    if(!fine || !reference.support_complete)throw std::runtime_error("incomplete reference");
    auto target=*fine;
    target[1]*=-1;target[2]*=-1;target[4]/=-q*q;
    if(!(std::isfinite(value_error) && value_error>=0. &&
         std::abs((*value)[0]-target[0])<=value_error))
        throw std::runtime_error("scalar flux outside error estimate");
    for(size_t i=0;i<errors.size();++i)
        if(!(std::isfinite(errors[i]) && errors[i]>=0. &&
             std::abs((*gradient)[i]-target[i])<=errors[i]))
            throw std::runtime_error("component outside error estimate");
    // A scan alone cannot inherit certification from a preceding call.
    direct.try_integrate<false>({},1e-6);
    if(direct.support_complete)throw std::runtime_error("scan certified support");
    std::cout << " checked";
}

int main(int argc, char** argv) {
    const std::string mode=argc==2?argv[1]:"";
    const bool filtered=mode=="--narrow" || mode=="--wide";
    if (argc>2 || (!mode.empty() && mode!="--fast" && mode!="--errors" && mode!="--ray-count" &&
                   mode!="--value-budget" && !filtered))return 2;
    double s, q, rho, x, y;
    std::cout << std::setprecision(17);
    while (std::cin >> s >> q >> rho >> x >> y) {
        lcbinint::ray_experiment::Solver solver(s, q, rho, x, y);
        std::cout << solver.m << ' ' << solver.X << ' ' << solver.Y;
        try {
            if(mode=="--ray-count") {
                double theta;
                if(!(std::cin>>theta))return 2;
                std::cout << ' ' << solver.positive_root_count(theta) << '\n';
                continue;
            }
            if(mode=="--value-budget") {
                if(!(std::cin>>solver.limb_c>>solver.value_atol))return 2;
                const auto value=solver.try_integrate<false>({},1e-6,false,true,true);
                if(!value || !solver.support_complete)throw std::runtime_error("incomplete value");
                std::cout << ' ' << (*value)[0] << ' ' << solver.integration_error[0] << '\n';
                continue;
            }
            if(mode=="--errors") {
                double c;
                if(!(std::cin>>c))return 2;
                check_errors(s,q,rho,x,y,c);
                std::cout << '\n';
                continue;
            }
            std::vector<int> certified_counts;
            std::vector<double> cuts;
            if(filtered) {
                const bool wider=mode=="--wide";
                const auto boxes=lcbinint::ray_experiment::projection::angular_root_boxes(
                    solver.a,solver.m,solver.X,solver.Y,solver.rho,wider);
                if(!boxes) {
                    std::cout << " inconclusive\n";
                    continue;
                }
                std::cout << " boxes";
                for(const auto& box:*boxes)
                    std::cout << ' ' << box.lo << ' ' << box.seed << ' ' << box.hi;
                std::cout << " contacts";
                cuts=solver.filtered_cuts<false>(wider,certified_counts);
                if(cuts.size()>2) {
                    std::vector<int> continued_counts;
                    if(solver.accounts_for_projection(cuts,wider,continued_counts) &&
                       continued_counts!=certified_counts)
                        throw std::runtime_error("continued and isolated sector counts disagree");
                }
            } else {
                cuts=mode=="--fast"?solver.cuts(16):solver.exact_cuts();
            }
            std::vector<std::pair<double,size_t>> contacts;
            const double period=2*lcbinint::ray_experiment::pi;
            const auto wrapped=[period](double theta) {
                const double angle=std::fmod(theta,period);
                return angle<0?angle+period:angle;
            };
            for (size_t i=1; i+1<cuts.size(); ++i) {
                const auto resolved=filtered?solver.contact_radii.count(cuts[i]):
                    solver.contact_motion.count(cuts[i]);
                contacts.emplace_back(wrapped(cuts[i]),resolved);
            }
            std::sort(contacts.begin(),contacts.end());
            for(auto [angle,motions]:contacts)std::cout << ' ' << angle << ' ' << motions;
            std::cout << " intervals";
            for (size_t i=1; i<cuts.size(); ++i) {
                const double midpoint=(cuts[i-1]+cuts[i])/2;
                const size_t count=filtered?certified_counts.at(i-1):
                    solver.roots(midpoint,solver.positive_root_count(midpoint)).size();
                std::cout << ' ' << wrapped(midpoint) << ' ' << count;
            }
        } catch (const std::exception& e) {
            std::cout << " error " << e.what();
        }
        std::cout << '\n';
    }
}
