#include "lcbinint/magnification/finite_source_magnifier.hpp"
#include "lcbinint/magnification/point_source_magnifier.hpp"
#include "lcbinint/magnification/probe_diagnostics.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
using namespace lcbinint;
using namespace lcbinint::magnification;
struct Measurement {
    double magnification=0, indicator=0, angular_error=0, radial_error=0;
    bool met=false;
    std::size_t maps=0, columns=0, angular_refinements=0, radial_refinements=0, reused_columns=0;
    std::string stop;
};
int main(int argc, char** argv) {
    if(argc!=3 && argc!=4)return 2;
    const bool fixed_only = argc==4 && std::string(argv[3])=="fixed-only";
    std::ifstream input(argv[1]); std::ofstream out(argv[2]);
    out<<"sample_id\tmethod\ttarget\tmagnification\tms\tmet\tindicator\tangular_error\tradial_error\tmaps\tcolumns\tangular_refinements\tradial_refinements\treused_columns\tstop_reason\n"<<std::setprecision(17);
    const std::array<const char*,5> names{"polar_adaptive","cartesian8","cartesian16","polar32","polar64"};
    std::string line;std::size_t index=0;
    while(std::getline(input,line)) {
        int key;double s,q,rho,x,y,c;std::istringstream ss(line);
        if(!(ss>>key>>s>>q>>rho>>x>>y>>c))continue;
        SourcePosition source{x,y};PointSourceMagnifier point;
        auto images=point.binary_images(s,1/q,source);
        double pm=0;std::vector<SourcePosition> seeds;
        for(const auto& im:images){pm+=1/std::abs(im.jacobian_determinant);seeds.push_back(im.position);}
        FiniteSourceSettings settings;settings.source_bins=4;settings.polar_source_bins=4;
        settings.caustic_bins=1400;settings.grid_ratio=4;settings.polar_grid_ratio=4;
        settings.limb_darkening_c=c;settings.automatic_source_bins=false;
        FiniteSourceMagnifier mag(settings);
        const double norm=3.141592653589793*rho*rho*(1-c/3);
        for(double target:{1e-3,1e-4}) {
            auto call=[&](int method) {
                Measurement measurement;
                if(method==0) {
                    AdaptivePolarRequest w;w.relative_tolerance=target;w.initial_angular_ratio=64;
                    struct Scope{AdaptivePolarRequest* prior;Scope(AdaptivePolarRequest& w):prior(adaptive_polar_request()){adaptive_polar_request()=&w;}~Scope(){adaptive_polar_request()=prior;}}scope(w);
                    const auto r=mag.binary_mag_preplanned(s,1/q,source,rho,pm,FiniteSourceMethod::inverse_ray_polar,4,&seeds,&point);
                    if(std::isfinite(r.magnification) && (r.converged!=w.met || r.error_estimate!=w.error_indicator || r.refinement_level!=w.largest_angular_depth))
                        throw std::runtime_error("native polar acceptance fields disagree with the retained controller");
                    measurement={r.magnification,w.error_indicator,w.angular_error,w.radial_error,w.met,w.maps,w.columns,w.angular_refinements,w.radial_refinements,w.reused_columns,w.stop_reason};
                } else if(method<=2) {
                    AdaptiveFluxRequest w;w.relative_target=target;w.target=target*norm;w.max_bins=512;w.budget=1000000;w.defect_correction=true;
                    struct Scope{AdaptiveFluxRequest* prior;bool light;ProbeCounters counters;Scope(AdaptiveFluxRequest& w):prior(adaptive_flux_request()),light(lightweight_flux_error_mode()),counters(probe_counters()){adaptive_flux_request()=&w;lightweight_flux_error_mode()=true;}~Scope(){adaptive_flux_request()=prior;lightweight_flux_error_mode()=light;probe_counters()=counters;}}scope(w);
                    const auto r=mag.binary_mag_preplanned(s,1/q,source,rho,pm,FiniteSourceMethod::inverse_ray_cartesian,method==1?8:16,&seeds,&point);
                    measurement.magnification=r.magnification;measurement.indicator=w.acceptance_indicator/norm;measurement.met=w.met;measurement.maps=w.new_maps;measurement.stop=w.stop_reason;
                } else {
                    const auto r=mag.binary_mag_preplanned(s,1/q,source,rho,pm,FiniteSourceMethod::inverse_ray_polar,method==3?32:64,&seeds,&point);
                    measurement.magnification=r.magnification;measurement.indicator=r.error_estimate;measurement.stop="fixed_grid";
                }
                return measurement;
            };
            std::array<std::vector<double>,5> times;std::array<Measurement,5> results;
            std::array<bool,5> failed{};
            for(int warm=0;warm<5;++warm){const int method=(warm+index)%5;if(fixed_only && method<3)continue;try{call(method);}catch(const std::exception& e){failed[method]=true;std::cerr<<key<<' '<<e.what()<<'\n';}}
            for(int rep=0;rep<3;++rep)for(int offset=0;offset<5;++offset) {
                const int method=(offset+index+rep)%5;if(failed[method])continue;
                if(fixed_only && method<3)continue;
                try{auto begin=std::chrono::steady_clock::now();results[method]=call(method);times[method].push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count());}
                catch(const std::exception& e){failed[method]=true;std::cerr<<key<<' '<<e.what()<<'\n';}
            }
            for(int method=0;method<5;++method) {
                if(fixed_only && method<3)continue;
                if(failed[method]){out<<key<<'\t'<<names[method]<<'\t'<<target<<"\tnan\tnan\t0\tinf\tinf\tinf\t0\t0\t0\t0\t0\texception\n";continue;}
                std::sort(times[method].begin(),times[method].end());const auto& r=results[method];
                out<<key<<'\t'<<names[method]<<'\t'<<target<<'\t'<<r.magnification<<'\t'<<times[method][1]<<'\t'<<r.met<<'\t'<<r.indicator<<'\t'<<r.angular_error<<'\t'<<r.radial_error<<'\t'<<r.maps<<'\t'<<r.columns<<'\t'<<r.angular_refinements<<'\t'<<r.radial_refinements<<'\t'<<r.reused_columns<<'\t'<<r.stop<<'\n';
            }
            out.flush();
        }
        ++index;
    }
}
