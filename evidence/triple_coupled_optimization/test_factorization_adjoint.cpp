#include "lcbinint/magnification/algebraic_boundary/triple/root_pair_reverse.hpp"
#include <random>
#include <iostream>
#include <cassert>
using namespace lcbinint::algebraic_boundary::triple::root_pair_detail;
int main(){std::mt19937 random(20261027);std::uniform_real_distribution<double> draw(-.5,.5);double worst=0;int count=0;
for(int sample=0;sample<400;++sample){const double m=draw(random),v=(sample%2?1:-1)*(.03+std::abs(draw(random)));std::array<double,5> q;for(double& x:q)x=draw(random);q[4]+=2;
 Arc<8> model;for(int k=0;k<5;++k){model.polynomial[k].value+=(m*m-v)*q[k];model.polynomial[k+1].value-=2*m*q[k];model.polynomial[k+2].value+=q[k];}for(auto& coefficient:model.polynomial)for(double& rhs:coefficient.dp)rhs=draw(random);
 assert(model.pair.finish(model.polynomial,m,v));std::array<double,5> aq;for(double& x:aq)x=draw(random);const double am=draw(random),av=draw(random);const auto ap=factorization_adjoint(model,am,av,aq);assert(ap);
 for(int j=0;j<8;++j){double forward=am*model.pair.mean.dp[j]+av*model.pair.square.dp[j],reverse=0;for(int k=0;k<5;++k)forward+=aq[k]*model.pair.quotient[k].dp[j];for(int k=0;k<7;++k)reverse+=(*ap)[k]*model.polynomial[k].dp[j];worst=std::max(worst,std::abs(forward-reverse)/(1+std::abs(forward)));++count;}}
for(int sample=0;sample<160;++sample){const lcbinint::algebraic_boundary::triple::Geometry geometry{.1,.15,.15,.2,.08,1.,-.4,.6};const double R=.3+sample*.01,basis=6*draw(random);std::array<double,8> motion;for(double& x:motion)x=draw(random);const Coefficients<8> coefficients(R,geometry,motion);Arc<8> model;assert(model.configure(R,geometry,basis,motion));std::array<double,7> a;for(double& x:a)x=draw(random);std::array<std::array<double,3>,2> b;for(auto& pole:b)for(double& x:pole)x=draw(random);const double rho=draw(random);const auto actual=coefficient_adjoint(coefficients,basis,a,b,rho);
for(int j=0;j<8;++j){double forward=rho*model.rho.dp[j];for(int k=0;k<7;++k)forward+=a[k]*model.polynomial[k].dp[j];for(int d=0;d<2;++d)for(int k=0;k<3;++k)forward+=b[d][k]*model.poles[d][k].dp[j];worst=std::max(worst,std::abs(actual[j]-forward)/(1+std::abs(forward)));++count;}}
std::cout<<count<<" transposed factorization components max "<<worst<<'\n';assert(worst<2e-11);}
