#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>
extern "C" void baseline_orbit(double, double, double, double, double, double, double, double, double, double*);
extern "C" void current_orbit(double, double, double, double, double, double, double, double, double, double*);
int main() {
    // Exercise changes in every cache key and angle, including interleaved calls.
    for (int k=0;k<1000;++k) {
        double a[3],b[3];
        double time=10000.+k*.1, s=.89+(k%3)*.01, alpha=-3.53+(k%5)*.02;
        double g1=.0029+(k%7)*.00001,g2=.00188+(k%11)*.00001,g3=-.00296;
        double szs=1.+(k%13)*.001,ar=1.+(k%17)*.001,ref=10063.+(k%19)*.01;
        baseline_orbit(time,s,alpha,g1,g2,g3,szs,ar,ref,a);
        current_orbit(time,s,alpha,g1,g2,g3,szs,ar,ref,b);
        for(int j=0;j<3;++j) if(a[j]!=b[j]) {std::printf("parity failure %d %d %.17g %.17g\n",k,j,a[j],b[j]);return 1;}
    }
    std::vector<double> before,after;
    volatile double checksum=0.;
    for(int rep=0;rep<9;++rep) for(int pass=0;pass<2;++pass) {
        bool old=(pass==(rep%2)); auto fn=old?baseline_orbit:current_orbit;
        auto begin=std::chrono::steady_clock::now();
        for(int i=0;i<100000;++i) {
            double out[3];fn(3824.+i*.067,.89096,-3.529,.002976,.001883,-.002958,1.0051,1.00035,10063.878,out);
            checksum+=out[0]+out[1]+out[2];
        }
        auto seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
        (old?before:after).push_back(seconds);
    }
    std::sort(before.begin(),before.end());std::sort(after.begin(),after.end());
    std::printf("{\"parity_configurations\":1000,\"exact_parity\":true,\"epochs_per_repeat\":100000,\"repeats\":9,\"before_seconds\":%.9g,\"after_seconds\":%.9g,\"speed_ratio\":%.9g,\"checksum\":%.17g}\n",before[4],after[4],before[4]/after[4],double(checksum));
}
