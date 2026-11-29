#pragma once
#include "patterson_rule.hpp"
#include <boost/math/quadrature/gauss.hpp>
#include <boost/math/quadrature/gauss_kronrod.hpp>
namespace lcbinint::algebraic_boundary::triple {
inline const PattersonRule& fold_gauss_rule(int level){
 static const auto rules=[](){std::array<PattersonRule,3> q{PattersonRule(3),PattersonRule(4),PattersonRule(5)};
  const auto& ax=boost::math::quadrature::gauss<double,15>::abscissa();const auto& aw=boost::math::quadrature::gauss<double,15>::weights();
  for(int j=0;j<15;++j){q[1].x[j]=(j<=7?1:-1)*ax[std::abs(7-j)];q[1].w[j]=aw[std::abs(7-j)];}
  const auto& bx=boost::math::quadrature::gauss_kronrod<double,31>::abscissa();const auto& bw=boost::math::quadrature::gauss_kronrod<double,31>::weights();
  for(int j=0;j<31;++j){q[2].x[j]=(j<=15?1:-1)*bx[std::abs(15-j)];q[2].w[j]=bw[std::abs(15-j)];}
  long double a[7][8]{};for(int j=0;j<7;++j){q[0].x[j]=q[1].x[2*j+1];long double power=1;for(int i=0;i<7;++i){a[i][j]=power;power*=q[0].x[j];}}
  for(int i=0;i<7;++i)a[i][7]=i%2?0:2.L/(i+1);
  for(int j=0;j<7;++j){int pivot=j;for(int i=j+1;i<7;++i)if(std::abs(a[i][j])>std::abs(a[pivot][j]))pivot=i;for(int k=j;k<8;++k)std::swap(a[j][k],a[pivot][k]);const auto d=a[j][j];for(int k=j;k<8;++k)a[j][k]/=d;for(int i=0;i<7;++i)if(i!=j){const auto c=a[i][j];for(int k=j;k<8;++k)a[i][k]-=c*a[j][k];}}
  for(int j=0;j<7;++j){q[0].w[j]=double(a[j][7]);if(!(q[0].w[j]>0))throw std::runtime_error("nonpositive fold Gauss subset");}
  for(auto& r:q){const int n=r.x.size(),nc=n/2;r.interp.assign((nc+1)*nc,0);std::vector<long double> bary(nc,1);for(int j=0;j<nc;++j)for(int k=0;k<nc;++k)if(j!=k)bary[j]/=(long double)r.x[2*j+1]-r.x[2*k+1];for(int k=0;k<n;k+=2){long double den=0;for(int j=0;j<nc;++j){auto v=bary[j]/((long double)r.x[k]-r.x[2*j+1]);r.interp[(k/2)*nc+j]=double(v);den+=v;}for(int j=0;j<nc;++j)r.interp[(k/2)*nc+j]/=double(den);}}
  return q;
 }();if(level<2||level>4)throw std::invalid_argument("fold Gauss level");return rules[level-2];
}
}
