#pragma once

#include "exact_radial_support.hpp"

namespace lcbinint::algebraic_boundary::exact_support_detail {

struct SupportRootBox {
    double lo=0,hi=0;
    int lower_sign=0,upper_sign=0;
};
struct SupportRootResult {
    bool completed=false;
    bool used_bounded=false;
    std::vector<SupportRootBox> boxes;
};

namespace bounded_detail {
using Coefficient=boost::multiprecision::number<boost::multiprecision::cpp_int_backend<
    256,256,boost::multiprecision::signed_magnitude,boost::multiprecision::unchecked,void>>;
// The bounded subdivision only adds centres and divides by small powers of
// two. Keep the 192-bit pass in two native unsigned limbs. Its 14 sums fit
// in the signed 256-bit range (including the optional 224-bit input tier).
struct WideCentre {
    using Limb = unsigned __int128;
    Limb lo=0, hi=0;
    WideCentre()=default;
    explicit WideCentre(const Integer& magnitude) {
        lo=magnitude.convert_to<Limb>();
        hi=(magnitude>>128).convert_to<Limb>();
    }
    WideCentre(Limb low,Limb high):lo(low),hi(high) {}
    WideCentre operator-() const {return {-lo,~hi+(lo==0)};}
    WideCentre& operator+=(WideCentre other) {
        lo+=other.lo;
        hi+=other.hi+(lo<other.lo);
        return *this;
    }
    WideCentre operator>>(int bits) const {
        // All callers shift by 1..14.
        return {(lo>>bits)|(hi<<(128-bits)),Limb(__int128(hi)>>bits)};
    }
};
inline int sign(WideCentre x,unsigned error) {
    if (x.hi>>127) {
        const auto absolute=-x;
        return absolute.hi || absolute.lo>error ? -1 : 2;
    }
    if (x.hi || x.lo>error) return 1;
    return !x.lo && !error ? 0 : 2;
}
template<class Int> struct BasicBox {
    double lo=0,hi=0;
    std::array<Int,15> b;
    unsigned error=0;
    int count=0;
};
using CoefficientBox=BasicBox<Coefficient>;
template<class Int> struct BasicResult {
    bool completed=false;
    std::vector<BasicBox<Int>> boxes;
};
using Result=BasicResult<Coefficient>;
template<class Int> inline int sign(const Int& value,unsigned error) {
    const Int bound(error);
    return value>bound?1:value<-bound?-1:value==0 && error==0?0:2;
}
template<class Int> inline int variations(const BasicBox<Int>& box) {
    int last=0,count=0;
    for(const auto& coefficient:box.b) {
        const int current=sign(coefficient,box.error);
        if(current==2)return -1;
        if(current) {
            count+=last && last!=current;
            last=current;
        }
    }
    return count;
}
template<class Int> inline Int floor_div(const Int& value,int bits) {
    if(!bits)return value;
    static_assert((__int128(-3)>>1)==-2, "bounded subdivision requires arithmetic right shift");
    return value>>bits;
}
template<class Int> inline std::pair<BasicBox<Int>,BasicBox<Int>> split(const BasicBox<Int>& box) {
    BasicBox<Int> left,right;
    if(box.error>=4096) {
        left.count=right.count=-1;
        return {std::move(left),std::move(right)};
    }
    const double mid=.5*(box.lo+box.hi);
    left.lo=box.lo;left.hi=right.lo=mid;right.hi=box.hi;
    // Each exact child coefficient is a convex combination of its parents.
    // Their common error therefore stays <= error; flooring adds < one unit.
    left.error=right.error=box.error+1;
    left.b[0]=box.b[0];right.b[14]=box.b[14];
    auto work=box.b;
    for(int k=1;k<=14;++k) {
        for(int j=0;j<=14-k;++j)work[j]+=work[j+1];
        left.b[k]=floor_div(work[0],k);
        right.b[14-k]=floor_div(work[14-k],k);
    }
    left.count=variations(left);right.count=variations(right);
    return {std::move(left),std::move(right)};
}
template<class Int=Coefficient> inline BasicResult<Int> isolate_box(const Box& source,int precision=192) {
    BasicResult<Int> out;
    using LocalBox=BasicBox<Int>;
    constexpr int max_bits=std::is_same_v<Int,__int128>?112:224;
    if(precision<32 || precision>max_bits)return out;
    int magnitude=0;
    for(const auto& coefficient:source.b)if(coefficient!=0)
        magnitude=std::max(magnitude,int(boost::multiprecision::msb(
            coefficient<0?-coefficient:coefficient))+1);
    const int drop=std::max(0,magnitude-precision);
    LocalBox first;
    first.lo=source.lo;first.hi=source.hi;
    for(int i=0;i<=14;++i) {
        const auto& value=source.b[i];
        const bool negative=value<0;
        const Integer absolute=negative?-value:value;
        const Integer center=absolute>>drop;
        // A nonzero coefficient rounded to zero already makes variations
        // indeterminate at this precision. Retry before scaling the rest.
        if(center==0 && absolute!=0)return out;
        if(!first.error && drop && absolute!=0)
            first.error=boost::multiprecision::lsb(absolute)<unsigned(drop);
        first.b[i]=negative?-Int(center):Int(center);
    }
    // At most precision bits initially, plus 14 summation bits and the small
    // accumulated error. Even precision=224 stays below the fixed 256 bits.
    first.count=variations(first);
    const double minimum=first.lo,maximum=first.hi;
    std::vector<LocalBox> pending;
    pending.push_back(std::move(first));
    int nodes=0;
    while(!pending.empty()) {
        if(++nodes>2048)return out;
        auto box=std::move(pending.back());pending.pop_back();
        if(box.count<0 || sign(box.b[0],box.error)==0 ||
           sign(box.b[14],box.error)==0)return out;
        if(!box.count)continue;
        if(box.count==1) {
            out.boxes.push_back(std::move(box));
            continue;
        }
        const double mid=.5*(box.lo+box.hi);
        if(!(mid>box.lo && mid<box.hi))return out;
        auto children=split(box);
        pending.push_back(std::move(children.second));
        pending.push_back(std::move(children.first));
    }
    std::sort(out.boxes.begin(),out.boxes.end(),
        [](const LocalBox& a,const LocalBox& b){return a.lo<b.lo;});
    auto refine=[](LocalBox& box) {
        const double mid=.5*(box.lo+box.hi);
        if(!(mid>box.lo && mid<box.hi))return false;
        auto children=split(box);
        if(children.first.count<0 || children.second.count<0 ||
           children.first.count+children.second.count!=1)return false;
        if(children.first.count==1)box=std::move(children.first);
        else box=std::move(children.second);
        return true;
    };
    for(std::size_t i=1;i<out.boxes.size();++i)
        for(int k=0;out.boxes[i-1].hi>=out.boxes[i].lo;++k)
            if(k==64 || !refine(out.boxes[i-1]) || !refine(out.boxes[i]))return out;
    for(auto& box:out.boxes)
        for(int k=0;box.lo==minimum || box.hi==maximum;++k)
            if(k==64 || !refine(box))return out;
    for(const auto& box:out.boxes)
        if(sign(box.b[0],box.error)==2 || sign(box.b[14],box.error)==2)return out;
    out.completed=true;
    return out;
}
} // namespace bounded_detail

inline SupportRootResult radial_support_roots(const PrimaryFrame& pf) {
    SupportRootResult out;
    Box source;
    if(!make_radial_bernstein_box(pf,source))return out;
    auto accept=[&](const auto& bounded) {
        if(!bounded.completed)return false;
        out.completed=out.used_bounded=true;
        for(const auto& box:bounded.boxes)
            out.boxes.push_back({box.lo,box.hi,bounded_detail::sign(box.b[0],box.error),
                bounded_detail::sign(box.b[14],box.error)});
        return true;
    };
    // A child coefficient is a floored convex combination. With 112
    // input bits even the largest unscaled degree-14 sum fits in 126 bits.
    if(accept(bounded_detail::isolate_box<__int128>(source,112)))return out;
    if(accept(bounded_detail::isolate_box<bounded_detail::WideCentre>(source)))return out;
    // Reuse the exact coefficients already formed; uncertainty never accepts
    // a sign, and does not require constructing the polynomial a second time.
    auto exact=isolate_bernstein(std::move(source));
    out.completed=exact.completed;
    for(const auto& box:exact.boxes)
        out.boxes.push_back({box.lo,box.hi,box.b[0]>0?1:box.b[0]<0?-1:0,
            box.b[14]>0?1:box.b[14]<0?-1:0});
    return out;
}

} // namespace lcbinint::algebraic_boundary::exact_support_detail
