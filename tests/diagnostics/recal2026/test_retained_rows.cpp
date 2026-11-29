#include "lcbinint/magnification/cartesian_run_fill.hpp"
#include <cassert>
#include <iostream>
using namespace lcbinint::magnification::detail;
int main(){
 struct State{bool inside;};
 auto classify=[](std::int64_t x,std::int64_t y){return State{x>=-100 && x<=100 && y>=-8 && y<=8};};
 auto inside=[](const State& s){return s.inside;};auto weight=[](std::int64_t,std::int64_t,const State&){return 1.;};
 auto boundary=[](const CartesianRun&,const State&,const State&,const State&,const State&){CartesianBoundaryContribution b;b.error_recorded=true;b.edges=2;return b;};
 auto normal=fill_cartesian_runs<State>({{0,0}},classify,inside,weight,boundary);
 int reused=0;
 std::function<std::optional<CartesianRetainedRun>(std::int64_t,std::int64_t)> saved=[&](auto x,auto y)->std::optional<CartesianRetainedRun>{
  if(y%2 || std::abs(y)>8 || x<-100 || x>100)return std::nullopt;
  ++reused;CartesianRetainedRun r;r.run={y,-100,100};r.area=201;return r;
 };
 auto& trace=default_cartesian_run_fill_trace();
 auto result=fill_cartesian_runs<State>({{0,0}},classify,inside,weight,boundary,{},trace,nullptr,nullptr,nullptr,32,&saved);
 assert(reused==9);assert(result.runs.size()==normal.runs.size());
 for(std::size_t j=0;j<result.runs.size();++j){assert(result.run_areas[j]==normal.run_areas[j]);assert(result.runs[j].run.lo==normal.runs[j].run.lo);assert(result.runs[j].run.hi==normal.runs[j].run.hi);assert(result.runs[j].run.iy==normal.runs[j].run.iy);}
 assert(result.counters.mapped_cell_evaluations<normal.counters.mapped_cell_evaluations);
 std::cout<<"retained rows preserve runs and flux while reducing evaluations: PASS\n";
}
