from pathlib import Path
root=Path('src/lcbinint/magnification/algebraic_boundary/triple')
p=root/'shape_transport.hpp';s=p.read_text();needle='const point_polynomial_detail::Cache<double>* stationary_cache=nullptr) {';assert needle in s;s=s.replace(needle,'const point_polynomial_detail::Cache<double>* stationary_cache=nullptr,int selected_arc=-1) {',1)
needle='    for(const auto& arc:topology.arcs) {\n        Endpoint lo,hi;';assert needle in s
s=s.replace(needle,'''    for(const auto& arc:topology.arcs) {
        if(selected_arc>=0&&int(next_anchor.count)!=selected_arc){
            if(!retained_proof||!geometry_cores)return false;
            const auto saved=anchor->arcs[next_anchor.count];resolved_arcs[resolved_count++]={saved.lo,saved.hi};next_anchor.arcs[next_anchor.count++]=saved;continue;
        }
        Endpoint lo,hi;''',1);p.write_text(s)
p=root/'patterson_stream.hpp';s=p.read_text();s=s.replace('#include <map>','#include <map>\n#include <tuple>\n#ifdef LCBININT_TRIPLE_MULTIRATE_ARCS\n#include "angular_sector_certificate.hpp"\n#endif')
needle='std::map<std::array<double,2>,shape_gradient_detail::RadialComplexPair> radial_roots;';assert needle in s
s=s.replace(needle,'''#ifdef LCBININT_TRIPLE_MULTIRATE_ARCS
 std::map<std::tuple<double,int,std::array<double,8>>,Point> arc_packets;
#endif
 '''+needle) # directive must start at beginning of line
s=s.replace('#endif\n#ifdef LCBININT_TRIPLE_MULTIRATE_ARCS','#endif\n#ifdef LCBININT_TRIPLE_MULTIRATE_ARCS')
needle=' std::vector<std::array<double,2>> previous_cells_;';assert needle in s
s=s.replace(needle,needle+'''
#ifdef LCBININT_TRIPLE_MULTIRATE_ARCS
 int arc_sector_=-1;bool lanes_checked_=false;std::vector<double> sector_cuts_,discovery_radii_;
 std::vector<std::unique_ptr<PattersonPanel>> lanes_;
 int selected_arc(const Point& point)const{
  int index=-1;for(std::size_t i=0;i<point.anchor.count;++i)if(sector_certificate_detail::sector(sector_cuts_,.5*(point.anchor.arcs[i].lo+point.anchor.arcs[i].hi))==arc_sector_){if(index>=0)return -1;index=int(i);}return index;
 }
 std::unique_ptr<PattersonPanel> lane(double a,double b,bool left,bool right,int sector){
  auto out=std::make_unique<PattersonPanel>(p_,a,b,left,right,options_,shared_,absolute_,relative_,uniform_,false,limb_weight_,true);
  out->context_=context_;out->owns_context_=false;out->arc_sector_=sector;out->sector_cuts_=sector_cuts_;out->events_=events_;out->hints_=hints_;out->origin_=origin_;out->base_=base_;out->slope_=slope_;out->moving_=moving_;out->band_=band_;out->safe_lo_=std::max(a,safe_lo_);out->safe_hi_=std::min(b,safe_hi_);return out;
 }
 bool start_lanes(int requested,int angular){
  if(lanes_checked_||arc_sector_>=0)return false;lanes_checked_=true;
  if(!band_||weighted_||band_->arcs.size()<2||band_->arcs.size()>3)return false;
  if(!context_->stationary_coefficients){if(shared_&&shared_->coefficients){if(!shared_->coefficients->point_signs)shared_->coefficients->point_signs=std::make_shared<point_polynomial_detail::Cache<double>>(p_);context_->stationary_coefficients=shared_->coefficients->point_signs;}else context_->stationary_coefficients=std::make_shared<point_polynomial_detail::Cache<double>>(p_);}
  const auto proof=sector_certificate_detail::certify(p_,*band_,map_.a,map_.b,*context_->stationary_coefficients);if(!proof)return false;sector_cuts_=*proof;
  for(int sector=0;sector<int(sector_cuts_.size());++sector)lanes_.push_back(lane(map_.a,map_.b,map_.left,map_.right,sector));return true;
 }
 void collect_lanes(){
  accepted_={};radial_error_=inner_error_=0;for(const auto& child:lanes_){const auto& r=child->result();accepted_.f0+=r.f0;accepted_.fh+=r.fh;accepted_.endpoint_error+=r.endpoint_error;for(int k=0;k<8;++k){accepted_.df0[k]+=r.df0[k];accepted_.dfh[k]+=r.dfh[k];}radial_error_+=child->radial_error();inner_error_+=child->inner_error();}accepted_.angular_error=radial_error_+inner_error_;accepted_.gradient_error.fill(INFINITY);accepted_.normalized_gradient_errors=true;reason="stream_arc_lanes_completed";
 }
 bool lane_point(double R,const std::array<double,8>& motion,Point*& output,const AngularTopology* predicted){
  const auto key=std::make_tuple(R,arc_sector_,motion);const auto cached=context_->arc_packets.find(key);if(cached!=context_->arc_packets.end()){output=&cached->second;return true;}
  Point* geometry=nullptr;if(!geometry_point(R,geometry,predicted))return false;const int index=selected_arc(*geometry);if(index<0){reason="stream_arc_sector_identity";return false;}
  Point value;value.topology=geometry->topology;value.anchor=geometry->anchor;const double gate=std::max(1e-12,relative_*.1*active_patterson_tuning().angular_scale);
  if(!shape_gradient_detail::radius(R,p_,value.topology,!uniform_,4,motion,value.value,context_->work,R,&value.anchor,context_->pairs.get(),gate,&value.angular_error,true,nullptr,active_patterson_tuning().critical_order,geometry->cores.get(),nullptr,index)){reason="stream_arc_transport";return false;}
  value.motion=motion;value.value_ready=true;output=&context_->arc_packets.emplace(key,std::move(value)).first->second;return true;
 }
#endif''')
needle='  auto found=context_->points.find(R);if(found!=context_->points.end()&&found->second.value_ready';assert needle in s
s=s.replace(needle,'''#ifdef LCBININT_TRIPLE_MULTIRATE_ARCS
  if(arc_sector_>=0)return lane_point(R,motion,output,predicted);
#endif
'''+needle,1)
s=s.replace(' bool geometry_point(double R,Point*& output){',' bool geometry_point(double R,Point*& output,const AngularTopology* predicted=nullptr){')
needle='AngularTopology topology;Anchor anchor;double seed_radius=R;if(!proposal(R,topology,seed_radius,anchor))return false;';assert needle in s
s=s.replace(needle,'AngularTopology topology;Anchor anchor;double seed_radius=R;if(predicted)topology=*predicted;else if(!proposal(R,topology,seed_radius,anchor))return false;',1)
needle='for(std::size_t i=0;i<entry.second.anchor.count;++i)for(double theta:';assert needle in s
s=s.replace(needle,'''for(std::size_t i=0;i<entry.second.anchor.count;++i)
#ifdef LCBININT_TRIPLE_MULTIRATE_ARCS
   if(arc_sector_<0||sector_certificate_detail::sector(sector_cuts_,.5*(entry.second.anchor.arcs[i].lo+entry.second.anchor.arcs[i].hi))==arc_sector_)
#endif
   for(double theta:''',1)
needle='for(const auto& entry:context_->points){if(entry.first<=map_.a||entry.first>=map_.b)continue;';assert needle in s
s=s.replace(needle,needle+'''
#ifdef LCBININT_TRIPLE_MULTIRATE_ARCS
   if(arc_sector_>=0&&std::find(discovery_radii_.begin(),discovery_radii_.end(),entry.first)==discovery_radii_.end())continue;
#endif''',1)
needle=' void inherit_stream(const PattersonPanel& parent){';pos=s.index(needle);end=s.index('\n',pos)
s=s[:end]+'''
#ifdef LCBININT_TRIPLE_MULTIRATE_ARCS
 void inherited_arc_identity(const PattersonPanel& parent){arc_sector_=parent.arc_sector_;sector_cuts_=parent.sector_cuts_;}
 bool branches_active()const{return !lanes_.empty();}
 bool refine_branches(int angular){
  std::size_t worst=0;double error=-1;for(std::size_t i=0;i<lanes_.size();++i){const double e=lanes_[i]->radial_error()+lanes_[i]->inner_error();if(e>error){error=e;worst=i;}}
  auto& child=lanes_[worst];if(child->level_>=child->split_level){const double middle=.5*(child->map_.a+child->map_.b);auto left=child->lane(child->map_.a,middle,child->map_.left,false,child->arc_sector_),right=child->lane(middle,child->map_.b,false,child->map_.right,child->arc_sector_);if(!left->refine(2,angular)||!right->refine(2,angular)){reason="stream_arc_split";return false;}child->trace_active_=false;child=std::move(left);lanes_.push_back(std::move(right));}
  else if(!child->refine(child->level_+1,angular)){reason=child->reason;return false;}
  collect_lanes();return true;
 }
#endif'''+s[end:]
needle=' bool refine(int requested,int angular){';assert needle in s
s=s.replace(needle,needle+'''
#ifdef LCBININT_TRIPLE_MULTIRATE_ARCS
  start_lanes(requested,angular);if(!lanes_.empty()){for(auto& child:lanes_)if(!child->refine(requested,angular)){reason=child->reason;return false;}collect_lanes();level_=std::max(level_,requested);angular_level_=std::max(angular_level_,angular);return true;}
#endif''',1)
needle='   for(const auto& cell:cells_)for(double x:probes.x){Point* geometry=nullptr;if(!geometry_point(mapped(cell,x)[0],geometry))return false;}';assert needle in s
s=s.replace(needle,'''   for(const auto& cell:cells_)for(double x:probes.x){const double R=mapped(cell,x)[0];
#ifdef LCBININT_TRIPLE_MULTIRATE_ARCS
    if(arc_sector_>=0)discovery_radii_.push_back(R);
#endif
    Point* geometry=nullptr;if(!geometry_point(R,geometry))return false;}''',1)
# Put a preprocessor directive at column 0 after the existing conditional field.
s=s.replace('#endif\n #ifdef','#endif\n#ifdef');p.write_text(s)
p=root/'fused_integrator.hpp';s=p.read_text();needle='template<bool Gradient=false,template<bool>class PanelWorkspace=RadialPanel>';pos=s.index(needle)
s=s[:pos]+'''#ifdef LCBININT_TRIPLE_MULTIRATE_ARCS
template<class T,class=void>struct has_branch_refinement:std::false_type{};
template<class T>struct has_branch_refinement<T,std::void_t<decltype(std::declval<T&>().branches_active())>>:std::true_type{};
#endif
'''+s[pos:]
needle='        const bool radial_dominates=';pos=s.index(needle)
s=s[:pos]+'''#ifdef LCBININT_TRIPLE_MULTIRATE_ARCS
        if constexpr(has_branch_refinement<PanelWorkspace<Gradient>>::value)if(panel.workspace->branches_active()){
            if(!panel.workspace->refine_branches(panel.angular_level)){out.reason=panel.workspace->reason;update_counters();return out;}++out.refinements;continue;
        }
#endif
'''+s[pos:];p.write_text(s)
