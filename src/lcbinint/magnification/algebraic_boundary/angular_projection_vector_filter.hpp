#pragma once
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#include <immintrin.h>
#pragma GCC push_options
#pragma GCC target("avx512f,avx512dq,fma")
#pragma GCC optimize("no-fast-math", "fp-contract=off")
namespace lcbinint::ray_experiment::projection::filter_detail::vector_filter {
using V=__m512d;
inline V set(double v){return _mm512_set1_pd(v);}
inline V mag(V v){return _mm512_abs_pd(v);}
using Mask=__mmask8;
inline Mask greater(V a,V b){return _mm512_cmp_pd_mask(a,b,_CMP_GT_OQ);}
inline unsigned bits(Mask m){return m;}
inline V blend(Mask m,V a,V b){return _mm512_mask_blend_pd(m,a,b);}
inline V fmsub(V a,V b,V c){return _mm512_fmsub_pd(a,b,c);}
inline V fnmadd(V a,V b,V c){return _mm512_fnmadd_pd(a,b,c);}
inline V load(const double* x){return _mm512_loadu_pd(x);}
inline void store(double* x,V v){_mm512_storeu_pd(x,v);}
inline double max_abs16(const double* x){
    return _mm512_reduce_max_pd(_mm512_max_pd(mag(load(x)),mag(load(x+8))));
}
inline V shift_one(V lo,V hi){
    return _mm512_castsi512_pd(_mm512_alignr_epi64(_mm512_castpd_si512(hi),_mm512_castpd_si512(lo),1));
}
inline void split_rows(const double* w,double* left,double* right){
    // Shift adjacent controls in registers. After eight averages the
    // remaining nine entries fit in one register plus a single neighbour.
    V lo=load(w),hi=load(w+8);
    const V end=set(w[16]);
    #pragma GCC unroll 8
    for(int k=1;k<=8;++k) {
        lo=(lo+shift_one(lo,hi))*set(.5);
        hi=(hi+shift_one(hi,end))*set(.5);
        left[k]=lo[0];right[16-k]=hi[8-k];
    }
    #pragma GCC unroll 8
    for(int k=9;k<=16;++k) {
        lo=(lo+shift_one(lo,hi))*set(.5);
        left[k]=lo[0];right[16-k]=lo[16-k];
    }
}
#include "angular_projection_vector_kernel.inc"
}
#pragma GCC pop_options

#pragma GCC push_options
#pragma GCC target("avx2,fma")
#pragma GCC optimize("no-fast-math", "fp-contract=off")
namespace lcbinint::ray_experiment::projection::filter_detail::avx2_filter {
using V=__m256d;
using Mask=__m256d;
inline V set(double v){return _mm256_set1_pd(v);}
inline V mag(V v){return _mm256_andnot_pd(set(-0.),v);}
inline Mask greater(V a,V b){return _mm256_cmp_pd(a,b,_CMP_GT_OQ);}
inline unsigned bits(Mask m){return _mm256_movemask_pd(m);}
inline V blend(Mask m,V a,V b){return _mm256_blendv_pd(a,b,m);}
inline V fmsub(V a,V b,V c){return _mm256_fmsub_pd(a,b,c);}
inline V fnmadd(V a,V b,V c){return _mm256_fnmadd_pd(a,b,c);}
inline V load(const double* x){return _mm256_loadu_pd(x);}
inline void store(double* x,V v){_mm256_storeu_pd(x,v);}
inline double max_abs16(const double* x){
    const V a=_mm256_max_pd(mag(load(x)),mag(load(x+4)));
    const V b=_mm256_max_pd(mag(load(x+8)),mag(load(x+12)));
    const V peak=_mm256_max_pd(a,b);
    return std::max(std::max(peak[0],peak[1]),std::max(peak[2],peak[3]));
}
inline void split_rows(double* w,double* left,double* right){
    for(int k=1;k<=16;++k) {
        for(int j=0;j<=16-k;j+=4)store(w+j,(load(w+j)+load(w+j+1))*set(.5));
        left[k]=w[0];right[16-k]=w[16-k];
    }
}
#include "angular_projection_vector_kernel.inc"
}
#pragma GCC pop_options
#endif
