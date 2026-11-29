#pragma once
#include "projection.hpp"
namespace lcbinint::algebraic_boundary::triple::projection_trial {
using Matrix=std::array<std::array<I,5>,5>;
using Power=std::array<surface_detail::RadialPolynomial,7>;
inline Matrix bezout(const std::array<I,7>&c,const std::array<I,7>&d,int order){
 std::array<I,6> p{},q{},pd{},qd{};for(int j=0;j<6;++j){p[j]=I(j+1)*c[j+1];q[j]=I(6-j)*c[j];pd[j]=I(j+1)*d[j+1];qd[j]=I(6-j)*d[j];}
 Matrix b{};for(int i=1;i<=5;++i)for(int j=0;j<i;++j){I v=p[i]*qd[j]-p[j]*qd[i];if(order)v=v+pd[i]*q[j]-pd[j]*q[i];for(int k=0;k<i-j;++k)b[i-1-k][j+k]=b[i-1-k][j+k]+v;}return b;
}
inline std::array<I,7> coefficients(const Power&power,I r,int order){
 std::array<I,7>c{};for(int j=0;j<7;++j)for(int k=8;k>=order;--k)c[j]=c[j]*r+I(angular_detail::choose(k,order))*power[j].c[k];return c;
}
inline bool taylor_nonsingular(const Power&power,double lo,double hi){
 const double mid=lo+(hi-lo)*.5;const I range(lo,hi),dr=range-I(mid);
 auto c0=coefficients(power,I(mid),0),c1=coefficients(power,I(mid),1);
 auto r0=coefficients(power,range,0),r1=coefficients(power,range,1),r2=coefficients(power,range,2);
 Matrix b0=bezout(c0,c0,0),b1=bezout(c0,c1,1),b2=bezout(r0,r2,1),square=bezout(r1,r1,0);
 for(int i=0;i<5;++i)for(int j=0;j<5;++j)b2[i][j]=b2[i][j]+square[i][j];
 std::array<std::array<double,10>,5>inverse{};
 for(int i=0;i<5;++i)for(int j=0;j<5;++j){inverse[i][j]=b0[i][j].lo+(b0[i][j].hi-b0[i][j].lo)*.5;inverse[i][j+5]=i==j;}
 for(int k=0;k<5;++k){int pivot=k;for(int i=k+1;i<5;++i)if(std::abs(inverse[i][k])>std::abs(inverse[pivot][k]))pivot=i;if(inverse[pivot][k]==0||!std::isfinite(inverse[pivot][k]))return false;std::swap(inverse[k],inverse[pivot]);double div=inverse[k][k];for(int j=0;j<10;++j)inverse[k][j]/=div;for(int i=0;i<5;++i)if(i!=k){double f=inverse[i][k];for(int j=0;j<10;++j)inverse[i][j]-=f*inverse[k][j];}}
 double norm=0;const I dr2(0,interval_detail::up(std::max(dr.lo*dr.lo,dr.hi*dr.hi)));
 for(int i=0;i<5;++i){double row=0;for(int j=0;j<5;++j){I z0{},z1{},z2{};for(int k=0;k<5;++k){I a(inverse[i][k+5]);z0=z0+a*b0[k][j];z1=z1+a*b1[k][j];z2=z2+a*b2[k][j];}I residual=I(i==j?1.:0.)-z0-dr*z1-dr2*z2;if(!residual.valid())return false;row=interval_detail::up(row+std::max(std::abs(residual.lo),std::abs(residual.hi)));}norm=std::max(norm,row);}
 return std::isfinite(norm)&&norm<1;
}
inline Result taylor_project(const Geometry&p,double lo,double hi,int depth){
 surface_detail::RadialPolynomial variable;variable.degree=1;variable.c[1]=I(1);const Power power=boundary_from_radius(variable,p).coefficients;
 struct Node{double lo,hi;int depth;};std::vector<Node>pending{{lo,hi,0}};Result out;
 while(!pending.empty()){auto n=pending.back();pending.pop_back();++out.tested;if(taylor_nonsingular(power,n.lo,n.hi)){++out.excluded;out.covered+=n.hi-n.lo;continue;}const double mid=n.lo+(n.hi-n.lo)*.5;if(n.depth>=depth||!(mid>n.lo&&mid<n.hi)){out.bands.emplace_back(n.lo,n.hi);continue;}pending.push_back({mid,n.hi,n.depth+1});pending.push_back({n.lo,mid,n.depth+1});}
 return out;
}
}
