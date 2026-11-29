#include "real_and_complex_product_rule.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/patterson_rule.hpp"
#include <iostream>
#include <cassert>
using namespace lcbinint::algebraic_boundary::triple;
int main(){using namespace complex_product_detail;double worst=0,fdworst=0;int count=0,declined=0;
for(int signature:{1,-1})for(double center:{-2.,-.8,-.1,.4,2.})for(double scale:{.02,.1,.5,2.})for(int n:{3,7}){J lo(-1),hi(1),c(center),s(scale);lo.dp[0]=1;hi.dp[1]=1;c.dp[2]=1;s.dp[3]=1;std::vector<J> nodes;for(double x:patterson_rule(n==3?2:3).x)nodes.push_back((lo+hi)*J(.5)+(hi-lo)*J(.5*x));const auto rule=make(nodes,lo,hi,c,s,signature);if(!rule){++declined;continue;}const int poly=(n+1)/2;
for(int k=0;k<n;++k){J value;for(int j=0;j<n;++j){const J x=nodes[j];J term(1);if(k>=poly){J d=x-c;term=root_pair_detail::root(d*d+J(signature)*s*s);}for(int power=0;power<(k<poly?k:k-poly);++power)term=term*x;value=value+rule->weight[j]*term;}
const auto integral=[&](double L,double H,double C,double S){long double sum=0;const auto& q=shape_gradient_detail::gauss_rule(128);for(int cell=0;cell<16;++cell)for(std::size_t j=0;j<q.x.size();++j){double x=L+(H-L)*(cell+(1+q.x[j])*.5)/16;sum+=q.w[j]*(H-L)/32*std::pow(x,k<poly?k:k-poly)*(k<poly?1:std::sqrt((x-C)*(x-C)+signature*S*S));}return double(sum);};double expected=integral(-1,1,center,scale);worst=std::max(worst,std::abs(expected-value.value)/(1+std::abs(expected)));for(int j=0;j<4;++j){std::array<double,4> a{-1,1,center,scale},b=a;double step=1e-5;a[j]-=step;b[j]+=step;double fd=(integral(b[0],b[1],b[2],b[3])-integral(a[0],a[1],a[2],a[3]))/(2*step);fdworst=std::max(fdworst,std::abs(fd-value.dp[j])/(1+std::abs(fd)));++count;}}
}std::cout<<count<<" real/complex product-rule FD components max "<<fdworst<<"; scalar "<<worst<<'\n';assert(count>500&&worst<2e-10&&fdworst<2e-8);}
