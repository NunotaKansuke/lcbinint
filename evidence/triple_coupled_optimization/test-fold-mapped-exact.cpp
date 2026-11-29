#include "fold_leading_jet.hpp"
#include "lcbinint/magnification/algebraic_boundary/triple/patterson_rule.hpp"
#include <cmath>
#include <iostream>
using namespace lcbinint::algebraic_boundary::triple;
using D=fold_leading_detail::D;
int main(){double maxv=0,maxd=0;int count=0;const auto& q=patterson_rule(2);for(int n=1;n<=500;++n){D a(.1+.002*n),b(a.value+.01+.0001*n),A(.2+.001*n);for(int j=0;j<8;++j){a.dp[j]=.001*(j+1)*std::sin(.03*n+j);b.dp[j]=.002*(j+1)*std::cos(.02*n+j);A.dp[j]=.003*(j+1)*std::sin(.01*n+j);}
 D sum,ld;for(std::size_t k=0;k<q.x.size();++k){double t=(q.x[k]+1)*.5;D R=a+(b-a)*D(t*t),jac=(b-a)*D(t);sum=sum+D(q.w[k])*R*A*root_pair_detail::root(R-a)*jac;ld=ld+D(q.w[k])*R*A*(R-a)*jac;}
 D d=b-a, exact=A*(D(2./3)*a*d*root_pair_detail::root(d)+D(2./5)*d*d*root_pair_detail::root(d)),exact_ld=A*(D(.5)*a*d*d+D(1./3)*d*d*d);maxv=std::max({maxv,std::abs(sum.value-exact.value)/(1+std::abs(exact.value)),std::abs(ld.value-exact_ld.value)/(1+std::abs(exact_ld.value))});for(int j=0;j<8;++j)maxd=std::max({maxd,std::abs(sum.dp[j]-exact.dp[j])/(1+std::abs(exact.dp[j])),std::abs(ld.dp[j]-exact_ld.dp[j])/(1+std::abs(exact_ld.dp[j]))});++count;}
 std::cout<<count<<" mapped fold cases, max value error "<<maxv<<", max derivative error "<<maxd<<'\n';return maxv<1e-13&&maxd<1e-13?0:1;}
