#include "lcbinint/magnification/algebraic_boundary/triple/regular_support.hpp"
#include <chrono>
#include <iostream>
namespace tr=lcbinint::algebraic_boundary::triple;
int main(){
 for(double rho:{.03,.15,.3}) {
 tr::Geometry p{.1,.15,rho,.2,.08,1.,-.4,.6};lcbinint::model::TripleLensGeometry g;g.masses=p.masses();auto l=p.lenses();for(int j=0;j<3;++j)g.lens_positions[j]={l[j].real(),l[j].imag()};
 lcbinint::magnification::PointSourceMagnifier point;auto images=point.triple_images(g,{p.X,p.Y});
 std::cout<<"rho "<<rho<<" images "<<images.size()<<"\n";
 for(auto image:images) {
  tr::Complex z(image.position.x,image.position.y);auto ball=tr::regular_support_detail::image_ball(z,p);
  std::cout<<z<<" ball "<<bool(ball);
  if(ball){auto t=std::chrono::steady_clock::now();auto ev=tr::regular_support_detail::event_plan(p,{z},64,1e-5);std::cout<<" radius "<<ball->r<<" plan "<<ev.completed<<" reason "<<ev.reason<<" events "<<ev.events.size()<<" boxes "<<ev.boxes<<" ms "<<1000*std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();}
  std::cout<<"\n";
 }
 }
}
