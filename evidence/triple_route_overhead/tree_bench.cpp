#include REGULAR_HEADER
#include <chrono>
#include <iostream>
namespace tr=lcbinint::algebraic_boundary::triple;
namespace rs=tr::regular_support_detail;
int main(){
 using clock=std::chrono::steady_clock;
 tr::Geometry p{.5,.4,.03,.2,.08,1.,-.4,.6};
 for(bool change:{false,true}) {
  double total=0;int accepted=0;
  tr::PreparedRegularSupport prepared;
  for(int run=0;run<40;++run) {
   if(change)p.a=1.+1e-4*(run%2);
   auto a=clock::now();
   for(int j=0;j<129;++j) {
    p.X=-.5+j*1.6/128.;p.Y=.15;
    auto result=prepared.caustic_clearance(p,.15);
    accepted+=result.second>=0;
   }
   auto elapsed=std::chrono::duration<double,std::milli>(clock::now()-a).count();
   if(run>=2)total+=elapsed;
  }
  std::cout<<(change?"changed":"warm")<<" "<<total/38<<" accepted "<<accepted<<"\n";
 }
}
