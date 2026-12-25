#pragma once
#include "astrometry.hpp"

// Keep target-specific arithmetic and its ABI inside the dispatched functions.
// Other compilers and CPUs use the same scalar image and limb equations.
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && !defined(LCBININT_ASTROMETRY_SCALAR)
#define LCBININT_ASTRO_VECTOR
#include <immintrin.h>
namespace lcbinint::astrometry::packed {
inline bool available() {return __builtin_cpu_supports("avx512f");}
#pragma GCC push_options
#pragma GCC target("avx512f")
#pragma GCC optimize("fp-contract=off")
using V=double __attribute__((vector_size(64)));
struct C {
    V x,y;
    C()=default;
    C(V x,V y):x(x),y(y){}
    explicit C(Z z):x(_mm512_set1_pd(z.real())),y(_mm512_set1_pd(z.imag())){}
};
inline C operator+(C a,C b){return {a.x+b.x,a.y+b.y};}
inline C operator-(C a,C b){return {a.x-b.x,a.y-b.y};}
inline C operator*(C a,C b){return {a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x};}
inline C operator*(double x,C a){return {x*a.x,x*a.y};}
inline C operator*(C a,V x){return {x*a.x,x*a.y};}
inline C conj(C z){return {z.x,-z.y};}
inline V dot(C a,C b){return a.x*b.x+a.y*b.y;}
inline V norm(C a){return dot(a,a);}
inline C inv_conj(C a){return a*(1./norm(a));}
inline C times_i(C a){return {-a.y,a.x};}
inline bool positive(V a){return _mm512_cmp_pd_mask(a,V{},_CMP_GT_OQ)==255;}
#pragma GCC pop_options
}
#endif
