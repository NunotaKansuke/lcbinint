#pragma once

#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && !defined(LCBININT_ASTROMETRY_SCALAR)
#include <immintrin.h>

namespace lcbinint::astrometry::packed {
// Change from eight samples per field to all fields per sample. Unused
// lanes are zero so a three- or six-field packet needs no padding.
template<int Rows>
__attribute__((target("avx512f"),always_inline))
inline void transpose(const __m512d* rows,__m512d (&f)[8]) {
    static_assert(Rows==3 || Rows==6);
    using V=__m512d;
    V p[8]{};
    for(int k=0;k<Rows;k+=2) {
        const V v=k+1<Rows?rows[k+1]:V{};
        p[k]=_mm512_unpacklo_pd(rows[k],v);
        p[k+1]=_mm512_unpackhi_pd(rows[k],v);
    }
    for(int k=0;k<2;++k) {
        const V a=_mm512_shuffle_f64x2(p[k],p[k+2],0x44);
        const V b=_mm512_shuffle_f64x2(p[k],p[k+2],0xee);
        const V c=_mm512_shuffle_f64x2(p[k+4],p[k+6],0x44);
        const V d=_mm512_shuffle_f64x2(p[k+4],p[k+6],0xee);
        f[k]=_mm512_shuffle_f64x2(a,c,0x88);
        f[k+2]=_mm512_shuffle_f64x2(a,c,0xdd);
        f[k+4]=_mm512_shuffle_f64x2(b,d,0x88);
        f[k+6]=_mm512_shuffle_f64x2(b,d,0xdd);
    }
}
} // namespace lcbinint::astrometry::packed
#endif
