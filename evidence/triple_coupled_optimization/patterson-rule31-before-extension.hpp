#pragma once
#include <array>
#include <vector>
#include <cmath>
#include <stdexcept>
namespace lcbinint::algebraic_boundary::triple {
// Gauss-Patterson 1/3/7/15/31: nested nodes, degree 1/5/11/23/47.
// One canonical table makes inherited coordinates bitwise identical.
struct PattersonRule {
 std::vector<double> x,w,interp;
 explicit PattersonRule(int level){
  if(level<1||level>5)throw std::invalid_argument("Patterson level");
  static constexpr double positive[16]={0,.11248894313318662575,.22338668642896688163,.33113539325797683309,.43424374934680255800,.53131974364437562397,.62110294673722640294,.70249620649152707861,.77459666924148337704,.83672593816886873550,.88845923287225699889,.92965485742974005667,.96049126870802028342,.98153114955374010687,.99383196321275502221,.99909812496766759766};
  static constexpr double weights[5][16]={
   {2},
   {.88888888888888888889,.55555555555555555556},
   {.45091653865847414235,.40139741477596222291,.26848808986833344073,.10465622602646726519},
   {.22551049979820668739,.21915685840158749640,.20062852937698902103,.17151190913639138079,.13441525524378422036,.092927195315124537686,.051603282997079739697,.017001719629940260339},
   {.11275525672076869161,.11195687302095345688,.10957842105592463824,.10566989358023480974,.10031427861179557877,.093627109981264473617,.085755920049990351154,.076879620499003531043,.067207754295990703540,.056979509494123357412,.046462893261757986541,.035957103307129322097,.025807598096176653565,.016446049854387810934,.0084345657393211062463,.0025447807915618744154}};
  const int m=1<<level,n=m-1,half=m/2-1,stride=1<<(5-level),nc=m/2-1;x.resize(n);w.resize(n);
  for(int k=0;k<=half;++k){const double node=positive[k*stride],weight=weights[level-1][k];x[half-k]=node;x[half+k]=-node;w[half-k]=w[half+k]=weight;}x[half]=0;
  if(nc){interp.resize((m/2)*nc);std::vector<long double> bary(nc,1);
   for(int j=0;j<nc;++j)for(int k=0;k<nc;++k)if(j!=k)bary[j]/=(long double)x[2*j+1]-x[2*k+1];
   for(int k=0;k<n;k+=2){long double denominator=0;for(int j=0;j<nc;++j){const long double value=bary[j]/((long double)x[k]-x[2*j+1]);interp[(k/2)*nc+j]=double(value);denominator+=value;}for(int j=0;j<nc;++j)interp[(k/2)*nc+j]/=double(denominator);}
  }
 }
};
inline const PattersonRule& patterson_rule(int level){switch(level){case 1:{static const PattersonRule q(1);return q;}case 2:{static const PattersonRule q(2);return q;}case 3:{static const PattersonRule q(3);return q;}case 4:{static const PattersonRule q(4);return q;}case 5:{static const PattersonRule q(5);return q;}default:throw std::invalid_argument("Patterson level");}}
}
