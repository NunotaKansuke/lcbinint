#include "lcbinint/magnification/algebraic_boundary/tangent/fused_geometry_screen.hpp"
#include <iostream>
using namespace lcbinint::algebraic_boundary::tangent::geometry_experiment;
int main(){for(unsigned depth=1;depth<=1000000;++depth){double nu=2*double(depth)*0x1p-53;double factor=screen_up(nu*screen_up(1+2*nu));__float128 exact=(__float128)nu/(1-(__float128)nu);if(!((__float128)factor>=exact)){std::cerr<<depth;return 1;}}std::cout<<"1000000 depth bounds enclose quad reference\n";}
