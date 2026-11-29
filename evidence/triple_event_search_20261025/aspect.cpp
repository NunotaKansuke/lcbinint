#include "lcbinint/magnification/algebraic_boundary/triple/radial_events.hpp"
#include <chrono>
namespace tr=lcbinint::algebraic_boundary::triple;
extern "C" void event_search(double*g,double ratio,double tol,double*out){tr::Geometry p{g[0],g[1],g[2],g[3],g[4],g[5],g[6],g[7]};tr::event_detail::experimental_split_ratio=ratio;
auto t=std::chrono::steady_clock::now();auto r=tr::radial_event_plan(p,1000000,tol);out[0]=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();out[1]=r.events.size();out[2]=r.boxes;out[3]=r.quad_boxes;out[4]=r.completed;out[5]=r.rmin;out[6]=r.rmax;out[7]=0;for(auto e:r.events)out[7]+=e.radius;
}
