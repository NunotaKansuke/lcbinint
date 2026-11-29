#include "lcbinint/magnification/algebraic_boundary/triple/regular_support.hpp"
#include <iostream>
using namespace lcbinint;namespace tr=algebraic_boundary::triple;
int main(){for(auto xy: {std::array<double,3>{.1,.15,.15},{.1,.15,.3},{.5,.4,.03}}){tr::Geometry p{xy[0],xy[1],xy[2],.2,.08,1,-.4,.6};model::TripleLensGeometry g;g.masses=p.masses();auto ls=p.lenses();for(int i=0;i<3;++i)g.lens_positions[i]={ls[i].real(),ls[i].imag()};magnification::PointSourceMagnifier point;auto images=point.triple_images(g,{p.X,p.Y});std::cout<<"source "<<p.rho<<" images "<<images.size()<<'\n';for(auto image:images){Complex z{image.position.x,image.position.y};auto ball=tr::regular_support_detail::image_ball(z,p);std::cout<<z<<" ball "<<(ball?ball->r:-1)<<'\n';}}}
