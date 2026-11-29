#include "lcbinint/magnification/cartesian_run_fill.hpp"
#include <cassert>
#include <iostream>
using namespace lcbinint::magnification::detail;
int main() {
    struct State { bool inside; };
    auto classify=[](std::int64_t x,std::int64_t y){return State{x>=-100 && x<=100 && y>=-4 && y<=4};};
    auto inside=[](const State& s){return s.inside;};
    auto weight=[](std::int64_t,std::int64_t,const State&){return 1.;};
    auto boundary=[](const CartesianRun&,const State&,const State&,const State&,const State&,const std::optional<State>&,const std::optional<State>&){CartesianBoundaryContribution c;c.error_recorded=true;return c;};
    auto baseline=fill_cartesian_runs<State>({{0,0}},classify,inside,weight,boundary);
    int blocks=0;
    std::function<std::optional<std::array<double,2>>(std::int64_t,std::int64_t,std::int64_t)> callback=[&](auto lo,auto hi,auto y)->std::optional<std::array<double,2>> {
        if(lo<-100 || hi>100 || y<-4 || y>4)return std::nullopt;
        ++blocks;return std::array<double,2>{double(hi-lo+1),.125};
    };
    auto& trace=default_cartesian_run_fill_trace();
    auto grouped=fill_cartesian_runs<State>({{0,0}},classify,inside,weight,boundary,{},trace,nullptr,nullptr,&callback);
    assert(blocks>0);assert(grouped.runs.size()==baseline.runs.size());
    double rem=0;
    for(std::size_t j=0;j<grouped.runs.size();++j){
        assert(grouped.runs[j].run.lo==baseline.runs[j].run.lo);
        assert(grouped.runs[j].run.hi==baseline.runs[j].run.hi);
        assert(grouped.runs[j].run.iy==baseline.runs[j].run.iy);
        assert(grouped.run_areas[j]==baseline.run_areas[j]);
        rem+=grouped.run_flux_errors[j][3];
    }
    assert(rem==blocks*.125);
    std::cout<<"exact rectangle runs and propagated block remainder: PASS, blocks="<<blocks<<"\n";
}
