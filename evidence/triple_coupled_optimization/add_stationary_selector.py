from pathlib import Path
p=Path('src/lcbinint/magnification/algebraic_boundary/triple/gradient_angular_chart.hpp');s=p.read_text().replace('#include "local_precision.hpp"','#include "local_precision.hpp"\n#include "angular_stationarity.hpp"');s=s.replace('Work& work,int endpoint_order=16,int interior_order=12,bool render=true) {','Work& work,int endpoint_order=16,int interior_order=12,bool render=true,const AngularStationarity* stationary=nullptr) {',1)
a=s.index('    double unused=0,left=lo,previous=');b=s.index('    if(minima.empty())return std::nullopt;',a)
s=s[:a]+'''    const auto append_minimum=[&](double left,double right){
        double a=left,b=right,c=(a+b)*.5,curvature=0,error=0;Evaluation<true> jet{};
        for(int iteration=0;iteration<24;++iteration){jet=ray.template sample<false>(c,error,&curvature);if(jet.dtheta<0)a=c;else b=c;const double next=c-jet.dtheta/curvature;if(std::abs(next-c)<1e-13*(1+std::abs(c)))break;c=std::isfinite(next)&&next>a&&next<b?next:(a+b)*.5;}
        jet=ray.template sample<false>(c,error,&curvature);double phi=jet.phi;
        if(!(phi>0)||error>1e-5*phi){const auto q=local_precision::evaluate<false>(local_precision::Q(R),local_precision::Q(c),p);phi=double(q.phi);error=64*std::numeric_limits<double>::epsilon()*std::abs(phi);++work.quad_samples;}
        if(phi>0&&curvature>0){const double scale=std::sqrt(2*phi/curvature);if(scale<(hi-lo)*.15&&std::isfinite(scale))minima.push_back({c,scale,phi,error});}
    };
    auto certified=stationary?stationary->minimum_brackets(lo,hi):std::nullopt;
    if(certified){for(const auto& bracket:*certified)append_minimum(bracket[0],bracket[1]);}
    else{double unused=0,left=lo,previous=ray.template sample<false>(lo,unused).dtheta;const int scans=32;
        for(int k=1;k<=scans;++k){const double right=lo+(hi-lo)*k/scans,current=ray.template sample<false>(right,unused).dtheta;if(previous<0&&current>0)append_minimum(left,right);left=right;previous=current;}
    }
''' +s[b:];p.write_text(s)
p=Path('src/lcbinint/magnification/algebraic_boundary/triple/root_pair_angular.hpp');s=p.read_text().replace('const std::array<double,N>* upper_motion=nullptr) {','const std::array<double,N>* upper_motion=nullptr,const AngularStationarity* stationary=nullptr) {',1).replace('complex_arc_geometry(ray,R,p,lo,hi,physical_ends,work,16,12,false)','complex_arc_geometry(ray,R,p,lo,hi,physical_ends,work,16,12,false,stationary)',1);p.write_text(s)
p=Path('src/lcbinint/magnification/algebraic_boundary/triple/shape_transport.hpp');s=p.read_text().replace('const GeometryCores* geometry_cores=nullptr) {','const GeometryCores* geometry_cores=nullptr,const point_polynomial_detail::Cache<double>* stationary_cache=nullptr) {',1).replace('std::optional<root_pair_detail::Coefficients<8>> coefficients;','std::optional<root_pair_detail::Coefficients<8>> coefficients;std::optional<AngularStationarity> stationary;',1);s=s.replace('        if(!concave)if(const auto pair=critical_arc<8>', '        if(!concave&&stationary_cache&&!stationary)stationary.emplace(R,p,*stationary_cache);\n        if(!concave)if(const auto pair=critical_arc<8>',1).replace('paired_transport?&upper_motion:nullptr)) {','paired_transport?&upper_motion:nullptr,stationary?&*stationary:nullptr)) {',1);p.write_text(s)
p=Path('src/lcbinint/magnification/algebraic_boundary/triple/patterson_stream.hpp');s=p.read_text().replace('ShapeGradientResult work;};','ShapeGradientResult work;std::shared_ptr<const point_polynomial_detail::Cache<double>> stationary_coefficients;};',1)
s=s.replace('  bool completed=shape_gradient_detail::radius(','''  if(!uniform_&&!context_->stationary_coefficients){if(shared_&&shared_->coefficients){if(!shared_->coefficients->point_signs)shared_->coefficients->point_signs=std::make_shared<point_polynomial_detail::Cache<double>>(p_);context_->stationary_coefficients=shared_->coefficients->point_signs;}else context_->stationary_coefficients=std::make_shared<point_polynomial_detail::Cache<double>>(p_);}
  bool completed=shape_gradient_detail::radius(''',1).replace('found->second.cores.get():nullptr);','found->second.cores.get():nullptr,context_->stationary_coefficients.get());',1)
p.write_text(s)
