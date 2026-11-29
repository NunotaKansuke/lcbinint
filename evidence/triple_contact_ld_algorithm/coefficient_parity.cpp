#include "lcbinint/magnification/algebraic_boundary/triple/support_resultant.hpp"
#include "resultant-before.hpp"
#include <iostream>
using namespace lcbinint::algebraic_boundary::triple;
int main(){int checks=0;for(int k=0;k<120;++k){
 Geometry p{.1+.001*k,.15-.0007*k,.03+.002*k,.2,.08,1.,-.4,.6};
 if(k%3==0){p.by=0;p.bx=-.7;}if(k%5==0){p.m1=.001;p.m2=.0001;}
 auto a=resultant_detail::support_raw(p,.04,3.1),b=resultant_before::support_raw(p,.04,3.1);
 for(int j=0;j<29;++j){if(a[j].value!=b[j].value || a[j].error!=b[j].error){std::cerr<<k<<" "<<j<<" mismatch\n";return 1;}++checks;}
 }std::cout<<checks<<" coefficient centres and error radii identical\n";}
