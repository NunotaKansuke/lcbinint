#include "lcbinint/magnification/algebraic_boundary/radial_support_seeds.hpp"
#include <iostream>
using namespace lcbinint::algebraic_boundary::exact_support_detail;
int main(){auto check=[](std::array<Dyadic,5> p,std::vector<double> expected){auto r=angular_roots(p);if(!r.completed||r.boxes.size()!=expected.size())return false;for(std::size_t i=0;i<expected.size();++i)if(!(r.boxes[i].lo<=expected[i]&&r.boxes[i].hi>=expected[i]))return false;return true;};
 if(!check({Dyadic(.03515625),Dyadic(0),Dyadic(-.625),Dyadic(0),Dyadic(1)},{-.75,-.25,.25,.75}))return 1;
 if(!check({Dyadic(-.0625),Dyadic(0),Dyadic(0),Dyadic(0),Dyadic(1)},{-.5,.5}))return 2;
 if(!check({Dyadic(0),Dyadic(.5),Dyadic(-1),Dyadic(-.5),Dyadic(1)},{-1,0,.5,1}))return 3;
 if(!check({Dyadic(.0625),Dyadic(-.5),Dyadic(1),Dyadic(0),Dyadic(0)},{.25}))return 4;
 if(angular_roots({}).completed)return 5;
 for(double x:{.1,-.1,1e-300,1e300}){Dyadic d(x);auto zero=(d+(-d));if(zero.n!=0)return 6;}
 using namespace lcbinint::algebraic_boundary;
 int identities=0;
 for(double a:{.3,1.,1.7})for(double m:{.01,.5,.99})for(double x:{-.1,.3})for(double y:{0.,.1})for(double radius:{.125,.75,1.5}) {
  PrimaryFrame pf{a,m,x,y,.003};auto p=angular_coefficients(radius,pf);auto d=positive_detail::polynomial<Dyadic>(pf);Dyadic R(radius),v=R*R,value=d.c[d.degree];for(int k=d.degree-1;k>=0;--k)value=value*v+d.c[k];
  auto I=Dyadic(12)*p[4]*p[0]-Dyadic(3)*p[3]*p[1]+p[2]*p[2];
  auto J=Dyadic(72)*p[4]*p[2]*p[0]+Dyadic(9)*p[3]*p[2]*p[1]-Dyadic(27)*p[4]*p[1]*p[1]-Dyadic(27)*p[3]*p[3]*p[0]-Dyadic(2)*p[2]*p[2]*p[2];
  auto difference=Dyadic(4)*I*I*I-J*J-Dyadic(27*4096)*R*R*R*R*value;
  if(difference.n!=0)return 7;++identities;
 }
 std::cout<<"exact discriminant identities="<<identities<<"\n";
 auto exact_zero=Dyadic(0)*Dyadic(.1);
 if(exact_zero.n!=0||exact_zero.e!=0)return 8;
 auto constant=angular_roots({Dyadic(1),Dyadic(0),Dyadic(0),Dyadic(0),exact_zero});
 if(!constant.completed||!constant.boxes.empty())return 9;
 std::cout<<"exact polynomial, complex roots, endpoint roots, multiplicity, zero-family and dyadic arithmetic passed\n";
}
