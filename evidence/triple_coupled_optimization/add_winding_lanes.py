from pathlib import Path
root=Path('src/lcbinint/magnification/algebraic_boundary/triple')
p=root/'radial_panel.hpp';s=p.read_text();needle='class BoundaryControlAtlas;';s=s.replace(needle,needle+'\n#ifdef LCBININT_TRIPLE_WINDING_ARCS\nnamespace winding_label_detail {class Plan;}\n#endif')
needle='template<> struct SharedCoefficientFrames<true>{';s=s.replace(needle,needle+'\n#ifdef LCBININT_TRIPLE_WINDING_ARCS\nstd::shared_ptr<winding_label_detail::Plan> winding_labels;\n#endif');p.write_text(s)
p=root/'patterson_stream.hpp';s=p.read_text().replace('#include <tuple>','#include <tuple>\n#ifdef LCBININT_TRIPLE_WINDING_ARCS\n#include "ray_winding_labels.hpp"\n#endif')
needle='std::unique_ptr<shape_gradient_detail::GeometryCores> cores;};';assert needle in s
s=s.replace(needle,'''std::unique_ptr<shape_gradient_detail::GeometryCores> cores;
#ifdef LCBININT_TRIPLE_WINDING_ARCS
 mutable bool winding_ready=false;mutable std::array<int,3> winding_phase{},lo_rank{},hi_rank{};
#endif
};''')
s=s.replace('bool lanes_checked_=false,gap_lanes_=false;','bool lanes_checked_=false,gap_lanes_=false,whole_gap_background_=false;')
needle=' std::vector<std::unique_ptr<PattersonPanel>> lanes_;';assert needle in s
s=s.replace(needle,needle+'''
#ifdef LCBININT_TRIPLE_WINDING_ARCS
 std::shared_ptr<winding_label_detail::Plan> winding_;int reference_lo_=0,reference_hi_=0;std::array<std::pair<double,unsigned>,2> fold_masks_{};unsigned fold_masks_count_=0;
 static int cyclic(int i,int n){return (i%n+n)%n;}
 bool label_point(const Point& point)const{
  if(point.winding_ready)return true;if(!winding_||!point.cores)return false;const int n=int(point.anchor.count);if(n<1||n>3)return false;const auto indices=winding_->indices(point.anchor.radius,&context_->work.quad_samples);if(!indices)return false;point.winding_phase=*indices;
  const Complex origin=std::conj(winding_->unit);for(int side=0;side<2;++side){std::array<std::pair<Complex,int>,3> order;
   for(int i=0;i<n;++i){Complex unit=origin*(*point.cores)[i][side].w;const double eps=64*std::numeric_limits<double>::epsilon();if(unit.real()>0&&unit.imag()*unit.imag()<eps*eps*std::norm(unit)){const bool below=side==0?(*indices)[2]>0:(*indices)[2]<0;unit={1,below?-eps:eps};}order[i]={unit,i};}
   std::sort(order.begin(),order.begin()+n,[](const auto& a,const auto& b){return sector_certificate_detail::ray_order(a.first,b.first);});for(int rank=0;rank<n;++rank)(side?point.hi_rank:point.lo_rank)[order[rank].second]=rank;
  }point.winding_ready=true;return true;
 }
 int arc_label(const Point& point,int i)const{return cyclic(point.lo_rank[i]-point.winding_phase[0]+reference_lo_,int(point.anchor.count));}
 int gap_label(const Point& point,int i,bool before=false)const{return cyclic(point.hi_rank[i]-(before?1:0)-point.winding_phase[1]+reference_hi_,int(point.anchor.count));}
 bool endpoint_selected(const Point& point,int i,bool upper)const{if(!label_point(point))return false;return gap_label(point,i,!upper)==arc_sector_;}
 void winding_fold_masks(){
  fold_masks_count_=0;const double period=2*std::acos(-1.);
  for(const auto& event:events_){if(event.radius!=map_.a&&event.radius!=map_.b)continue;if(fold_masks_count_==2)break;bool overlap=false;for(const auto& other:events_)if(&other!=&event&&other.radius_lo<=event.radius_hi&&other.radius_hi>=event.radius_lo)overlap=true;if(overlap)continue;
   const bool left=event.radius==map_.a;const auto f=event_detail::physical(event.radius,event.coordinate,p_,event.reciprocal);if(!f||f->r==0)continue;const bool positive=(left?f->r:-f->r)>0;sector_certificate_detail::MovingRay ray{event.radius,event.coordinate,0,0,event.reciprocal};double probe=.5*(map_.a+map_.b);bool proved=false;
   for(int attempt=0;attempt<7;++attempt){if(sector_certificate_detail::fold_ray_collar(p_,ray,event,probe,left,positive,left?safe_lo_:safe_hi_)){proved=true;break;}probe=event.radius+(probe-event.radius)*.5;}if(!proved)continue;
   Point* point=nullptr;if(!geometry_point(probe,point)||!label_point(*point))continue;const int n=int(point->anchor.count);double theta=std::arg(ray.unit(probe));unsigned mask=0;int matches=0;
   if(positive){for(int i=0;i<n;++i){const auto& a=point->anchor.arcs[i];const double mid=.5*(a.lo+a.hi),angle=mid+std::remainder(theta-mid,period);if(angle>a.lo+1e-12&&angle<a.hi-1e-12){++matches;if(gap_lanes_){mask|=1u<<gap_label(*point,i);mask|=1u<<gap_label(*point,i,true);}else mask|=1u<<arc_label(*point,i);}}}
   else{for(int i=0;i<n;++i){int next=-1;for(int j=0;j<n;++j)if(point->hi_rank[j]==(point->hi_rank[i]+1)%n)next=j;if(next<0)continue;const double lo=point->anchor.arcs[i].hi;double width=point->anchor.arcs[next].lo-lo;while(width<=0)width+=period;const double mid=lo+.5*width,angle=mid+std::remainder(theta-mid,period);if(angle>lo+1e-12&&angle<lo+width-1e-12){++matches;if(gap_lanes_)mask|=1u<<gap_label(*point,i);else{mask|=1u<<arc_label(*point,i);mask|=1u<<arc_label(*point,next);}}}}
   if(matches==1)fold_masks_[fold_masks_count_++]={event.radius,mask};
  }
 }
#endif''')
needle='  if(sector_rays_.empty())return true;bool found=false;';assert needle in s
s=s.replace(needle,'''#ifdef LCBININT_TRIPLE_WINDING_ARCS
  if(winding_){for(unsigned j=0;j<fold_masks_count_;++j)if(fold_masks_[j].first==R)return bool(fold_masks_[j].second&(1u<<sector));return true;}
#endif
'''+needle)
needle=' int selected_arc(const Point& point)const{';assert needle in s
s=s.replace(needle,needle+'''
#ifdef LCBININT_TRIPLE_WINDING_ARCS
  if(winding_){if(!label_point(point))return -1;for(int i=0;i<int(point.anchor.count);++i)if(arc_label(point,i)==arc_sector_)return i;return -1;}
#endif''')
s=s.replace('#ifdef LCBININT_TRIPLE_FOLD_SECTORS\n  left=left&&relevant_fold(a,sector);', '#if defined(LCBININT_TRIPLE_FOLD_SECTORS) || defined(LCBININT_TRIPLE_WINDING_ARCS)\n  left=left&&relevant_fold(a,sector);')
needle='out->gap_lanes_=gap_lanes_;';s=s.replace(needle,needle+'''out->whole_gap_background_=whole_gap_background_;
#ifdef LCBININT_TRIPLE_WINDING_ARCS
 out->winding_=winding_;out->reference_lo_=reference_lo_;out->reference_hi_=reference_hi_;out->fold_masks_=fold_masks_;out->fold_masks_count_=fold_masks_count_;
#endif
''',1)
needle='  if(!band_||!moving_||weighted_||band_->arcs.size()<2||band_->arcs.size()>3)return false;';s=s.replace(needle,needle+'''
#ifdef LCBININT_TRIPLE_WINDING_ARCS
  if(events_.empty())return false;
#endif''')
needle='#ifdef LCBININT_TRIPLE_FOLD_SECTORS\n  auto proof=';assert needle in s
s=s.replace(needle,'''#ifdef LCBININT_TRIPLE_WINDING_ARCS
  if(shared_&&shared_->winding_labels)winding_=shared_->winding_labels;
  else{double lo=INFINITY,hi=0;for(const auto& e:events_){lo=std::min(lo,e.radius_lo);hi=std::max(hi,e.radius_hi);}winding_=std::make_shared<winding_label_detail::Plan>(p_,*context_->stationary_coefficients,lo,hi);if(shared_)shared_->winding_labels=winding_;}
  if(!winding_->covers(map_.a,map_.b)||!label_point(*center))return false;reference_lo_=center->winding_phase[0];reference_hi_=center->winding_phase[1];gap_lanes_=uniform_;whole_gap_background_=gap_lanes_;sector_cuts_.resize(center->anchor.count);for(std::size_t i=0;i<sector_cuts_.size();++i)sector_cuts_[i]=double(i);winding_fold_masks();
#elif defined(LCBININT_TRIPLE_FOLD_SECTORS)
  auto proof=''',1)
s=s.replace('gap_lanes_=uniform_;\n  if(!proof&&uniform_)', 'gap_lanes_=uniform_;whole_gap_background_=gap_lanes_;\n  if(!proof&&uniform_)')
s=s.replace('#ifndef LCBININT_TRIPLE_FOLD_SECTORS\n  if(!proof)', '#if !defined(LCBININT_TRIPLE_FOLD_SECTORS) && !defined(LCBININT_TRIPLE_WINDING_ARCS)\n  if(!proof)')
s=s.replace('if(gap_lanes_&&!sector_rays_.empty()){','if(gap_lanes_&&whole_gap_background_){')
old='if(sector_id(R,middle)==arc_sector_){';assert old in s
s=s.replace(old,'''bool chosen;
#ifdef LCBININT_TRIPLE_WINDING_ARCS
 if(winding_){if(!label_point(geometry))return false;chosen=gap_label(geometry,int(li))==arc_sector_;}else
#endif
 chosen=sector_id(R,middle)==arc_sector_;if(chosen){''',1)
old='sector_id(entry.first,entry.second.cores?(*entry.second.cores)[i][2].w:std::polar(1.,.5*(entry.second.anchor.arcs[i].lo+entry.second.anchor.arcs[i].hi)))==arc_sector_';assert old in s;s=s.replace(old,'selected_arc(entry.second)==int(i)')
needle='    if(arc_sector_>=0&&gap_lanes_&&sector_id(entry.first,entry.second.cores?';pos=s.index(needle);end=s.index('\n',pos)
old=s[pos:end]
s=s[:pos]+'''#ifdef LCBININT_TRIPLE_WINDING_ARCS
    if(arc_sector_>=0&&gap_lanes_&&winding_){if(!endpoint_selected(entry.second,int(i),theta==entry.second.anchor.arcs[i].hi))continue;}else
#endif
'''+old+s[end:]
s=s.replace('#if defined(LCBININT_TRIPLE_MULTIRATE_ARCS) && defined(LCBININT_TRIPLE_FOLD_SECTORS)','#if defined(LCBININT_TRIPLE_MULTIRATE_ARCS) && (defined(LCBININT_TRIPLE_FOLD_SECTORS) || defined(LCBININT_TRIPLE_WINDING_ARCS))')
s=s.replace('if(arc_sector_>=0&&gap_lanes_&&sector_rays_.empty()){','if(arc_sector_>=0&&gap_lanes_&&!whole_gap_background_){')
p.write_text(s)
