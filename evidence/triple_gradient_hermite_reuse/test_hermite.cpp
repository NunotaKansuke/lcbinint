#include "lcbinint/magnification/algebraic_boundary/triple/gradient_hermite.hpp"
#include <random>
#include <iostream>
using namespace lcbinint::algebraic_boundary::triple;
int main(){
 for(int level:{3,4,5})for(bool weighted:{false,true}){
  const auto& q=shape_gradient_detail::hermite_rule(level,weighted);long double moment=weighted?acosl(-1.L)/2:2;double worst=0;
  for(int power=0;power<2*int(q.x.size());++power){
   long double sum=0;for(int i=0;i<int(q.x.size());++i){const long double x=q.x[i];sum+=q.value[i]*powl(x,power);if(power)sum+=q.derivative[i]*power*powl(x,power-1);}
   if(power && power%2==0)moment*=weighted?(long double)(power-1)/(power+2):(long double)(power-1)/(power+1);
   const long double exact=power%2?0:moment;worst=std::max(worst,double(fabsl(sum-exact)));
   if(fabsl(sum-exact)>1e-11L)throw std::runtime_error("Hermite moment");
  }
  std::cout<<level<<" "<<weighted<<" "<<worst<<"\n";
 }
 std::mt19937 random(1783);std::uniform_real_distribution<double> u(-1,1);
 for(int i=0;i<200;++i){Geometry p{u(random),u(random),.1+.2*std::abs(u(random)),.2,.08,1.,-.4,.6};double R=.3+1.4*std::abs(u(random)),theta=3*u(random);const auto a=shape_gradient_detail::polar_mixed(R,theta,p);
  for(double h:{1e-5,3e-6}){
   const auto rp=evaluate<true>(R+h,theta,p),rm=evaluate<true>(R-h,theta,p),tp=evaluate<true>(R,theta+h,p),tm=evaluate<true>(R,theta-h,p);
   auto close=[](double a,double b){if(std::abs(a-b)>2e-5*(1+std::abs(b)))throw std::runtime_error("mixed jet finite difference");};
   close(a.rr,(rp.dR-rm.dR)/(2*h));close(a.rt,(tp.dR-tm.dR)/(2*h));close(a.tt,(tp.dtheta-tm.dtheta)/(2*h));
   for(int j=0;j<8;++j){close(a.rp[j],(rp.dp[j]-rm.dp[j])/(2*h));close(a.tp[j],(tp.dp[j]-tm.dp[j])/(2*h));}
  }
 }
 std::cout<<"PASS mixed spatial/parameter jets\n";
}
