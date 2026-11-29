#include "experiments/boundary-support-overlay/src/lcbinint/magnification/ld_saddle_error.hpp"
#include <cassert>
int main() {
 using namespace lcbinint::magnification::detail;
 for(long double a:{2.4L,1.7L,3.0L})for(long double b:{6.7L,8.1L}) {
  const long double d=b-a,A=-128.5L,B=128.5L;
  const auto p2=[](long double t){return t*t*t*(std::log(std::abs(t))/3-1.L/9);};
  const auto integral=[&](long double y){return p2(y-a)-d*saddle_log_primitive(y-a)+p2(y-b)+d*saddle_log_primitive(y-b);};
  const auto derivative=[&](long double y,int order) {
   const long double t=y-a,u=y-b;
   if(order==1)return 2*t*std::log(std::abs(t))+t-d*(std::log(std::abs(t))+1)+2*u*std::log(std::abs(u))+u+d*(std::log(std::abs(u))+1);
   if(order==3)return 2/t+d/(t*t)+2/u-d/(u*u);
   return 4/(t*t*t)+6*d/(t*t*t*t)+4/(u*u*u)-6*d/(u*u*u*u);
  };
  long double exact=integral(B)-integral(A);
  for(int k=-128;k<=128;++k){const long double lambda=(k-a)*(k-b);if(lambda!=0)exact-=lambda*std::log(std::abs(lambda));}
  exact-=(derivative(B,1)-derivative(A,1))/24;
  exact+=7*(derivative(B,3)-derivative(A,3))/5760;
  exact-=31*(derivative(B,5)-derivative(A,5))/967680;
  const double lp=a-std::floor(a),rp=b-std::floor(b);
  const double got=saddle_square_log_moment(lp)+saddle_square_log_moment(rp)+double(d)*(saddle_log_moment(rp)-saddle_log_moment(lp));
  assert(std::abs(exact-got)<1e-7L);
 }
 for(long double phase:{.1L,.5L,.9L}) {
  const auto got=saddle_log_moments(phase);
  assert(std::abs(got[0]-saddle_log_moment(phase))<1e-9);
  assert(std::abs(got[1]-saddle_square_log_moment(phase))<1e-9);
  const long double a=-128.5L-phase,b=128.5L-phase,la=std::log(std::abs(a)),lb=std::log(std::abs(b));
  long double exact=b*b*b*b*(lb/4-1.L/16)-a*a*a*a*(la/4-1.L/16);
  for(int k=-128;k<=128;++k){const long double t=k-phase;exact-=t*t*t*std::log(std::abs(t));}
  exact-=(3*b*b*lb+b*b-3*a*a*la-a*a)/24;
  exact+=7*(6*lb-6*la)/5760;
  exact-=31*(-6/(b*b)+6/(a*a))/967680;
  assert(std::abs(exact-got[2])<2e-7);
 }

}
