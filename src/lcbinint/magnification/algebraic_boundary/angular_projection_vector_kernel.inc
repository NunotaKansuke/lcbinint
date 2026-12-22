// Included in each vector namespace so the complete arithmetic, including
// the Schur matrix, inherits its instruction set and rounding options.
constexpr int lanes=sizeof(V)/sizeof(double);
constexpr int tiles=(17+lanes-1)/lanes;
struct B {
    V hi,lo,err;
    B():hi(set(0)),lo(set(0)),err(set(0)){}
    B(double x):hi(set(x)),lo(set(0)),err(set(0)){}
    B(V x):hi(x),lo(set(0)),err(set(0)){}
    B(V h,V l,V e):hi(h),lo(l),err(e){}
};
inline void twosum(V a,V b,V& c,V& r){
    c=a+b;
    const V z=c-a;
    r=(a-(c-z))+(b-z);
}
inline B operator-(B a){return {-a.hi,-a.lo,a.err};}
// Error-free TwoSum for the leading terms leaves only two rounded low
// additions. The radius includes these and rounding of the radius itself.
inline B operator+(B a,B b){
    V h,l,c,cl;
    twosum(a.hi,b.hi,h,l);
    V t=l+a.lo, low=t+b.lo;
    twosum(h,low,c,cl);
    return {c,cl,(a.err+b.err+set(0x1p-52)*(mag(t)+mag(low))+set(radius_floor))*set(1+16*radius_epsilon)};
}
inline B operator-(B a,B b){return a+(-b);}
// FMA gives the residual of the high product. The radius covers rounding
// in both cross products, their accumulation, and the omitted low product.
inline B operator*(B a,B b){
    const V p=a.hi*b.hi,x=a.hi*b.lo,y=a.lo*b.hi;
    const V t=fmsub(a.hi,b.hi,p)+x,low=t+y;
    V c,cl;twosum(p,low,c,cl);
    const V round=mag(a.lo*b.lo)+set(0x1p-52)*(mag(x)+mag(y)+mag(t)+mag(low));
    const V err=mag(a.hi)*b.err+mag(b.hi)*a.err+a.err*b.err;
    return {c,cl,(err+round+set(radius_floor))*set(1+32*radius_epsilon)};
}
// The quotient estimate need not be exact: bound its error from the
// enclosed residual and a strict lower bound on the denominator.
inline B divide(B a,B b){
    const V lower=mag(b.hi)*set(1-4*radius_epsilon)-b.err;
    const V q=a.hi/b.hi,rem=(fnmadd(q,b.hi,a.hi)+a.lo)-q*b.lo;
    V h,l;twosum(q,rem/b.hi,h,l);
    const B residual=a-B(h,l,set(0))*b;
    V err=((mag(residual.hi)+mag(residual.lo)+residual.err)/lower+set(radius_floor))*set(1+32*radius_epsilon);
    const auto valid=greater(lower,set(0));
    return {h,l,blend(valid,set(INFINITY),err)};
}
// Scaling both limbs by 2, 4, or 8 is exact for finite normal results.
inline B scale_power(B x,double factor) {
    return {x.hi*set(factor),x.lo*set(factor),x.err*set(factor)+set(radius_floor)};
}
#include "angular_projection_schur.inc"

inline B sample(V u,V v,B a,B m,B X,B Y,B rho) {
    const V n=u*u+v*v,re=u*u-v*v,im=-2.*u*v;
    B b[5][5]{};
    projection_schur_matrix(u,v,n,re,im,a,m,X,Y,rho,b);

    B det(1);
    const auto swap_mask=[](Mask mask,B& x,B& y) {
        const B preserve=x;
        x.hi=blend(mask,x.hi,y.hi);
        x.lo=blend(mask,x.lo,y.lo);
        x.err=blend(mask,x.err,y.err);
        y.hi=blend(mask,y.hi,preserve.hi);
        y.lo=blend(mask,y.lo,preserve.lo);
        y.err=blend(mask,y.err,preserve.err);
    };
    for(int k=0;k<5;++k) {
        // Simultaneous symmetric row and column exchanges leave the determinant invariant.
        // Select each lane's strongest diagonal pivot with conditional swaps.
        for(int i=k+1;i<5;++i) {
            const auto sw=greater(mag(b[i][i].hi)-b[i][i].err,mag(b[k][k].hi)-b[k][k].err);
            if(!bits(sw))continue;
            swap_mask(sw,b[k][k],b[i][i]);
            for(int j=k+1;j<i;++j)swap_mask(sw,b[k][j],b[j][i]);
            for(int j=i+1;j<5;++j)swap_mask(sw,b[k][j],b[i][j]);
        }
        det=det*b[k][k];
        const B reciprocal=k<3?divide(B(1),b[k][k]):B();
        for(int i=k+1;i<5;++i){
            const B f=k<3?b[k][i]*reciprocal:divide(b[k][i],b[k][k]);
            for(int j=i;j<5;++j)b[i][j]=b[i][j]-f*b[k][j];
        }
    }
    const V n2=n*n,n4=n2*n2;
    return divide(det,B(n4*n2*n));
}
struct Sample {double hi,lo,err;};
struct alignas(64) Coeff {
    double h[24]{},l[24]{},r[24]{};
    B get(int i) const {return {load(h+i),load(l+i),load(r+i)};}
    void put(int i,B b){store(h+i,b.hi);store(l+i,b.lo);store(r+i,b.err);}
    void copy(int i,const Coeff& from,int j){h[i]=from.h[j];l[i]=from.l[j];r[i]=from.r[j];}
    bool known(int i)const{return std::abs(h[i])*(1-4*radius_epsilon)>r[i];}
    bool bounded(int i)const{return std::isfinite(h[i])&&std::isfinite(l[i])&&std::isfinite(r[i]);}
};
inline int changes(const Coeff& b,int& known){
    unsigned positive=0,negative=0;
    for(int i=0;i<17;i+=lanes) {
        const auto s=b.get(i);const V mag=s.err*set(1+4*radius_epsilon);
        positive|=bits(greater(s.hi,mag))<<i;
        negative|=bits(greater(-mag,s.hi))<<i;
    }
    // Fully known signs permit a single adjacent-sign bit mask.
    const unsigned signs=(positive|negative)&0x1ffff;
    known=__builtin_popcount(signs);
    if(known==17)return __builtin_popcount((positive^(positive>>1))&0xffff);
    int pos=0,neg=0;
    for(unsigned i=0;i<=16;++i){
        const int p=(negative&(1<<i))?-100:std::max(pos,neg+(i!=0));
        const int n=(positive&(1<<i))?-100:std::max(neg,pos+(i!=0));
        pos=p;neg=n;
    }
    return std::max(pos,neg);
}
inline void split_box(Coeff w,Coeff& left,Coeff& right) {
    left.copy(0,w,0);right.copy(16,w,16);
    for(int k=1;k<=16;++k){
        for(int j=0;j<=16-k;j+=lanes) {
            const B sum=w.get(j)+w.get(j+1);
            w.put(j,{sum.hi*set(.5),sum.lo*set(.5),sum.err*set(.5)+set(radius_floor)});
        }
        left.copy(k,w,0);right.copy(16-k,w,16-k);
    }
}
inline int count_box(const Coeff& b,int depth,int& budget) {
    int known=0;const int n=changes(b,known);
    if(n<=1 || !known || (n==2 && depth>=20) || depth==26 || --budget<0)return n;
    Coeff left,right;split_box(b,left,right);
    if(!left.known(16))return n;
    const int nleft=count_box(left,depth+1,budget);
    return std::min(n,nleft+count_box(right,depth+1,budget));
}
inline bool isolate_box(const Coeff& b,double lo,double hi,double off,int depth,int& budget,std::vector<AngularRootBox>& out) {
    int known=0;const int n=changes(b,known);
    if(!n)return true;
    if(n==1 && b.known(0) && b.known(16) && (b.h[0]>0)!=(b.h[16]>0)) {
        Filter<Narrow>::Controls center{};
        for(int i=0;i<=16;++i)center[i].value=(long double)b.h[i]+b.l[i];
        out.push_back({off+std::atan(lo),off+std::atan(lo+(hi-lo)*Filter<Narrow>::seed(center)),off+std::atan(hi)});return true;
    }
    if(!known || depth==26 || --budget<0)return false;
    Coeff left,right;split_box(b,left,right);
    if(!left.known(16))return false;
    const double mid=.5*(lo+hi);
    return isolate_box(left,lo,mid,off,depth+1,budget,out)&&isolate_box(right,mid,hi,off,depth+1,budget,out);
}

// Convex subdivision cannot amplify absolute control-point error.
// Carry one radius for the 17 Bernstein coefficients; an ambiguous sign
// asks the existing double-double isolator to resolve the whole chart.
struct RoundedControls { alignas(64) double h[24]{}; };
inline int rounded_changes(const RoundedControls& w,double error) {
    unsigned pos=0,neg=0;
    for(int i=0;i<17;i+=lanes) {
        const auto h=load(w.h+i);
        pos|=bits(greater(h,set(error)))<<i;
        neg|=bits(greater(set(-error),h))<<i;
    }
    if(((pos|neg)&0x1ffff)!=0x1ffff)return -1;
    return __builtin_popcount((pos^(pos>>1))&0xffff);
}
inline double split_rounded(RoundedControls& w,RoundedControls& left,RoundedControls& right,
                            double error,double scale) {
    left.h[0]=w.h[0];right.h[16]=w.h[16];
    split_rows(w.h,left.h,right.h);
    return std::nextafter(error+32*std::numeric_limits<double>::epsilon()*scale+
        32*std::numeric_limits<double>::min(),INFINITY);
}
// A warm chart only needs the Descartes bound. Use the same stopping
// rules as count_box, but retry the untouched chart on any uncertain sign.
inline int count_rounded(RoundedControls w,double error,int depth,int& budget) {
    const int n=rounded_changes(w,error);
    if(n<=1 || (n==2 && depth>=20) || depth==26 || --budget<0)return n;
    const double scale=std::max(std::abs(w.h[16]),max_abs16(w.h));
    if(!(scale<0x1p1000))return -1;
    RoundedControls left,right;
    const double child_error=split_rounded(w,left,right,error,scale);
    const int l=count_rounded(left,child_error,depth+1,budget);
    if(l<0)return -1;
    const int r=count_rounded(right,child_error,depth+1,budget);
    return r<0 ? -1 : std::min(n,l+r);
}
inline bool isolate_rounded(RoundedControls w,double error,double lo,double hi,double off,
                            int depth,std::vector<AngularRootBox>& out) {
    const int changes=rounded_changes(w,error);
    if(changes<0)return false;
    if(!changes)return true;
    if(depth>=26 && changes>1)return false;
    const double scale=std::max(std::abs(w.h[16]),max_abs16(w.h));
    if(!(scale<0x1p1000))return false;
    if(changes==1) {
        // The scale cancels in the root. Normalization is only necessary
        // outside the exponent range of the binary64 Horner evaluation.
        if(scale<0x1p-850 || scale>0x1p850)return false;
        static constexpr double choose[]{1,16,120,560,1820,4368,8008,11440,12870,
                                         11440,8008,4368,1820,560,120,16,1};
        std::array<double,17> coefficients;
        for(int i=0;i<=16;++i)coefficients[i]=w.h[i]*choose[i];
        const double seed=Filter<Narrow>::bracketed_seed(coefficients);
        out.push_back({off+std::atan(lo),off+std::atan(lo+(hi-lo)*seed),off+std::atan(hi)});
        return true;
    }
    RoundedControls left,right;
    const double child_error=split_rounded(w,left,right,error,scale);
    const double mid=.5*(lo+hi);
    return isolate_rounded(left,child_error,lo,mid,off,depth+1,out) &&
           isolate_rounded(right,child_error,mid,hi,off,depth+1,out);
}
// Transpose the interpolation matrix so eight Bernstein controls share a vector.
inline B lane_weights(int chart,int tile,int k) {
    const auto& w=Filter<Wide>::weights()[chart];
    B out{};
    for(int l=0;l<lanes && tile*lanes+l<17;++l) {
        const auto v=w[tile*lanes+l][k];
        const double hi=static_cast<double>(v.value);
        const __float128 rem=v.value-__float128(hi);
        const double lo=static_cast<double>(rem);
        out.hi[l]=hi;out.lo[l]=lo;
        out.err[l]=(v.error+std::abs(lo)*radius_epsilon+radius_floor)*(1+8*radius_epsilon);
    }
    return out;
}
inline std::optional<int> count(double a,double m,double X,double Y,double rho,std::vector<AngularRootBox>* roots=nullptr) {
    if (!(a>0 && m>0 && m<1 && rho>0) || !std::isfinite(a) ||
        !std::isfinite(X) || !std::isfinite(Y) || !std::isfinite(rho))return std::nullopt;
    const auto& ww=[]()->const auto& {
        static const auto weights=[] {
            std::array<std::array<std::array<B,17>,tiles>,2> w;
            for(int j=0;j<2;++j)for(int g=0;g<tiles;++g)for(int k=0;k<17;++k)w[j][g][k]=lane_weights(j,g,k);
            return w;
        }();
        return weights;
    }();
    Sample samples[17];
    static constexpr auto directions=[] {
        struct Table {double u[24],v[24];};
        Table d{};
        for(int i=0;i<24;++i) {
            const int k=i%17;
            const double t=(k<9?2*k-8:1+2*(k-9)-8)*0.125;
            d.u[i]=k<9?1:-t;d.v[i]=k<9?t:1;
        }
        return d;
    }();
    for(int i=0;i<17;i+=lanes) {
        const auto b=sample(load(directions.u+i),load(directions.v+i),a,m,X,Y,rho);
        for(int l=0;l<lanes&&i+l<17;++l) {
            if(!std::isfinite(b.hi[l])||!std::isfinite(b.lo[l])||!std::isfinite(b.err[l]))return std::nullopt;
            samples[i+l]={b.hi[l],b.lo[l],b.err[l]};
        }
    }
    int total=0,budget=128;
    for(int chart=0;chart<2;++chart){
        Coeff control;
        for(int g=0;g<tiles;++g) {
            // Accumulate the exact residuals of the high product and high sum.
            // Normalize the accumulated low terms after the full dot product.
            V high=set(0),low=set(0),tail_size=set(0),radius=set(0);
            for(int k=0;k<=16;++k) {
                const auto sample=samples[k];
                const auto weight=ww[chart][g][k];
                const V sh=set(sample.hi),sl=set(sample.lo),sr=set(sample.err);
                const V product=weight.hi*sh;
                const V residual=fmsub(weight.hi,sh,product);
                V next,carry;twosum(high,product,next,carry);high=next;
                const V cross1=weight.hi*sl,cross2=weight.lo*sh;
                low+=((residual+carry)+cross1)+cross2;
                tail_size+=mag(residual)+mag(carry)+mag(cross1)+mag(cross2);
                radius+=(mag(weight.hi)+mag(weight.lo))*sr+
                    (mag(sh)+mag(sl)+sr)*weight.err+mag(weight.lo*sl);
            }
            V h,l;twosum(high,low,h,l);
            // At most 17 low accumulations and three additions per term.
            // The final inflation also covers the positive radius sums.
            const V err=(radius+tail_size*set(64*radius_epsilon)+set(radius_floor))*set(1+128*radius_epsilon);
            control.put(lanes*g,{h,l,err});
        }
        for(int i=0;i<=16;++i)if(!control.bounded(i))return std::nullopt;
        if(!control.known(0)||!control.known(16))return std::nullopt;
        RoundedControls centers;
        double radius=0.;
        for(int i=0;i<=16;++i) {
            centers.h[i]=control.h[i];
            radius=std::max(radius,std::abs(control.l[i])+control.r[i]);
        }
        radius=std::nextafter(radius,INFINITY);
        if(roots) {
            const auto begin=roots->size();
            const double offset=chart?2*std::atan(1.):0;
            if(!isolate_rounded(centers,radius,-1,1,offset,0,*roots)) {
                roots->resize(begin);
                if(!isolate_box(control,-1,1,offset,0,budget,*roots))return std::nullopt;
            }
        } else {
            int remaining=budget;
            const int n=count_rounded(centers,radius,0,remaining);
            if(n<0)total+=count_box(control,0,budget);
            else {total+=n;budget=remaining;}
        }
    }
    return std::min(16,total);
}
