#include "lcbinint/magnification/algebraic_boundary/triple/patterson_rule.hpp"
#include <iostream>
using namespace lcbinint::algebraic_boundary::triple;
int main(){int count=0;long double worst=0;for(int mode:{1,2})for(int level=1;level<=5;++level){const auto& q=weighted_patterson_rule(level,mode);for(int power=0;power<(int)q.x.size();++power){long double sum=0;for(size_t i=0;i<q.x.size();++i)sum+=q.w[i]*std::pow((long double)q.x[i],power);long double exact=0;if(!(power%2)){int k=power/2;if(mode==1){exact=std::acos(-1.L)/2;for(int j=1;j<=k;++j)exact*=((long double)j-.5L)/(j+1);}else exact=4.L/((power+1.L)*(power+3.L));}worst=std::max(worst,std::abs(sum-exact));++count;}}
 std::cout<<count<<" weighted moments maximum error "<<(double)worst<<"\n";return worst<1e-13?0:1;}
