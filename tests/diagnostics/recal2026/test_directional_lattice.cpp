#include "lcbinint/magnification/cartesian_run_fill.hpp"
#include <cassert>
#include <limits>
#include <iostream>
using namespace lcbinint::magnification::detail;
int main(){
 CartesianRunFillResult coarse;coarse.runs.push_back({{-3,-7,4},0});coarse.runs.push_back({{2,5,9},0});
 for(auto factors:{std::array<int,2>{2,1},std::array<int,2>{1,2},std::array<int,2>{2,2}}){
  auto seeds=lift_cartesian_component_run_seeds(coarse,0,factors[0],factors[1]);assert(seeds && seeds->size()==2);
  for(int j=0;j<2;++j){assert((*seeds)[j].ix==coarse.runs[j].run.lo*factors[0]);assert((*seeds)[j].iy==coarse.runs[j].run.iy*factors[1]);}
 }
 assert(!lift_cartesian_component_run_seeds(coarse,0,1,-1));
 coarse.runs[0].run.iy=std::numeric_limits<std::int64_t>::max();assert(!lift_cartesian_component_run_seeds(coarse,0,1,2));
 std::cout<<"directional seed scaling, negative coordinates and overflow: PASS\n";
}
