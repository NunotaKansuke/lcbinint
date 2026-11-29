from pathlib import Path
p=Path('src/lcbinint/magnification/algebraic_boundary/triple/shape_transport.hpp');s=p.read_text().replace('std::array<std::array<Ray::Core,2>,3>','std::array<std::array<Ray::Core,3>,3>');s=s.replace('    std::array<Arc,3> arcs{};','    std::array<Arc,3> arcs{};bool geometry_verified=false;',1);s=s.replace('    std::array<AngularArc,3> resolved_arcs{};std::size_t resolved_count=0;','''    std::array<AngularArc,3> resolved_arcs{};std::size_t resolved_count=0;
    const bool retained_proof=anchor&&anchor->geometry_verified&&anchor->radius==R&&anchor->count==topology.arcs.size();bool all_retained=retained_proof;''',1)
s=s.replace('            for(std::size_t i=0;i<resolved_count;++i)for(int turn:{-1,0,1}) {','''            const bool retained=retained_proof&&lo.theta==anchor->arcs[resolved_count].lo&&hi.theta==anchor->arcs[resolved_count].hi;all_retained=all_retained&&retained;
            if(!all_retained)for(std::size_t i=0;i<resolved_count;++i)for(int turn:{-1,0,1}) {''',1)
s=s.replace('            double unused=0;if(!packet){const auto middle=', '''            if(retained&&with_limb&&geometry_cores){const auto& core=(*geometry_cores)[resolved_count-1][2];if(core.theta==(lo.theta+hi.theta)*.5&&core.phi>0){midpoint_core=core;have_midpoint=true;}}
            double unused=0;if(!packet&&!retained){const auto middle=''',1)
s=s.replace('    if(anchor)*anchor=next_anchor;','    next_anchor.geometry_verified=true;if(anchor)*anchor=next_anchor;',1);p.write_text(s)
p=Path('src/lcbinint/magnification/algebraic_boundary/triple/patterson_stream.hpp');s=p.read_text().replace('mixed_declined_=false;','mixed_declined_=false,geometry_probe_=false;');s=s.replace('   }return true;\n  };','   }value.anchor.geometry_verified=true;return true;\n  };',1)
s=s.replace('ray.sample<false>((lo.theta+hi.theta)*.5,error).phi','ray.sample<false>((lo.theta+hi.theta)*.5,error,nullptr,&(*value.cores)[i][2]).phi',1)
s=s.replace('(high_degree_?8.:(uniform_?3.:2.))','(geometry_probe_?INFINITY:(high_degree_?8.:(uniform_?3.:2.)))');
s=s.replace('weighted_(weighted&&!high_degree_){zero_errors_.fill(INFINITY);','''weighted_(weighted&&!high_degree_){zero_errors_.fill(INFINITY);
#ifdef LCBININT_TRIPLE_GEOMETRY_PREFLIGHT
  geometry_probe_=uniform_&&!weighted_;
#endif''',1)
a=s.index(' bool complex_cells(){');s=s[:a]+''' bool boundary_resolved(){
  const auto& witnesses=patterson_rule(3);bool okay=true;
  for(auto& cell:cells_){if(!build_curve(cell,2))return false;
   for(std::size_t k=0;k<witnesses.x.size();k+=2){const double x=witnesses.x[k];const auto node=mapped(cell,x);AngularTopology guess;if(!predict(cell,x,guess))return false;Point* actual=nullptr;if(!geometry_point(node[0],actual))return false;if(actual->anchor.radius!=node[0]||actual->anchor.count!=guess.arcs.size())return false;
    std::array<bool,3> used{};for(const auto& arc:guess.arcs){int selected=-1;double best=INFINITY,shift=0;const double center=(arc.lo+arc.hi)*.5;for(std::size_t j=0;j<actual->anchor.count;++j)if(!used[j]){const auto& root=actual->anchor.arcs[j];const double s=2*std::acos(-1.)*std::round((center-(root.lo+root.hi)*.5)/(2*std::acos(-1.))),distance=std::abs((root.lo+root.hi)*.5+s-center);if(distance<best){best=distance;selected=int(j);shift=s;}}
     if(selected<0)return false;used[selected]=true;const auto& root=actual->anchor.arcs[selected];const double delta=std::abs(arc.lo-root.lo-shift)+std::abs(arc.hi-root.hi-shift);
     if(delta>.5*relative_*(root.hi-root.lo))okay=false;
    }
   }
  }return okay;
 }
''' +s[a:]
s=s.replace('   complex_cells();\n   for(auto& cell:cells_)','''   if(geometry_probe_){
    if(boundary_resolved())charts_checked_=true;
    else{geometry_probe_=false;cells_.clear();real_cells();for(const auto& cell:cells_)for(double x:probes.x){Point* geometry=nullptr;if(!geometry_point(mapped(cell,x)[0],geometry))return false;}complex_cells();}
   }else complex_cells();
   for(auto& cell:cells_)''',1)
p.write_text(s)
