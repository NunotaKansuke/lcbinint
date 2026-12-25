#include "astrometry.hpp"
#include "astrometry_vector.hpp"
#include "astrometry_transpose.hpp"
#include "point_source_magnifier.hpp"
#include "binary_caustic_tree.hpp"

namespace lcbinint::astrometry {
std::pair<double,int> triple_clearance(const double*,double);
namespace {
// The Newton and parity checks reject nonfinite images. No recovery of
// infinities from a complex product is needed on this path.
inline Z product(Z a,Z b) {
    return {a.real()*b.real()-a.imag()*b.imag(),a.real()*b.imag()+a.imag()*b.real()};
}

struct InverseMap {
    Z shear{};
    Z cubic{};
    double inverse_det=0.;
    Z displacement(Z dw) const {return (dw-shear*std::conj(dw))*inverse_det;}
};

template<int L> struct Lens {
    std::array<Z,L> pole;
    std::array<double,L> mass;
    explicit Lens(const double* x) {
        if constexpr(L==2) {
            const double q=x[3],s=x[4];
            mass={1/(1+q),q/(1+q)};
            pole={-s*mass[1],s*mass[0]};
        } else {
            mass={1-x[3]-x[4],x[3],x[4]};
            pole={0.,x[5],Z(x[6],x[7])};
        }
    }
    template<int N,int D> bool image(Z& z,Z source,Z offset,Packet<N,D>& result,int& parity,InverseMap* predictor,double center_parity,Z origin,bool parity_only=false) const {
        // Local inverse of the real 2x2 lens Jacobian. For disk samples
        // continue the centre images, avoiding another polynomial solve.
        for(int iteration=0;iteration<8;++iteration) {
            Z g=z-source,k{};
            std::array<Z,L> h,h2;
            for(int i=0;i<L;++i) {
                const Z d=z-pole[i];
                h[i]=d*(1/std::norm(d));
                const Z t=mass[i]*h[i];
                h2[i]=product(t,h[i]);
                g-=t;
                k+=h2[i];
            }
            const double det=1-std::norm(k);
            if(!std::isfinite(det) || std::abs(det)<1e-13)return false;
            const double inv=1/det,mu=std::abs(inv);
            const Z step=(g-product(k,std::conj(g)))*inv;
            if(!(std::norm(step)<1e-29*(1+std::norm(z)))){z-=step;continue;}
            if(predictor) {
                predictor->shear=k;
                predictor->inverse_det=inv;
                predictor->cubic={};
                for(int i=0;i<L;++i)predictor->cubic+=product(h2[i],h[i]);
            }
            else if((det<0)!=(center_parity<0))return false;
            parity+=det<0?1:-1;
            if constexpr(N==0)if(predictor && parity_only)return true;
            // Treat the source centre as a fixed numerical origin. This
            // avoids subtracting two large squared positions for distant
            // sources. The centroid is translated back after normalization.
            const Z pos=D==6?z-origin:z;
            const double x=pos.real(),y=pos.imag();
            result[0]+=mu;
            result[1]+=mu*x;
            result[2]+=mu*y;
            if constexpr(D==6) {
                result[3]+=mu*x*x;
                result[4]+=mu*x*y;
                result[5]+=mu*y*y;
            }
            if constexpr(N) {
                Z cubic{};
                for(int i=0;i<L;++i)cubic+=product(h2[i],h[i]);
                auto tangent=[&](int j,Z rhs,Z dk) {
                    const Z dz=(rhs-product(k,std::conj(rhs)))*inv;
                    dk-=product(2.*cubic,std::conj(dz));
                    const double dmu=2*inv*mu*(k.real()*dk.real()+k.imag()*dk.imag());
                    const Z dm=mu*dz+dmu*pos;
                    result[D*j]+=dmu;
                    result[D*j+1]+=dm.real();
                    result[D*j+2]+=dm.imag();
                    if constexpr(D==6) {
                        result[D*j+3]+=x*(dm.real()+mu*dz.real());
                        result[D*j+4]+=y*dm.real()+mu*x*dz.imag();
                        result[D*j+5]+=y*(dm.imag()+mu*dz.imag());
                    }
                };
                tangent(1,1.,0.);
                tangent(2,Z(0,1),0.);
                tangent(3,offset,0.);
                if constexpr(L==2) {
                    const double d=mass[0]*mass[0],shift=(pole[0]-pole[1]).real()*d;
                    tangent(4,d*(h[1]-h[0])+shift*k,
                        d*(product(h[1],h[1])-product(h[0],h[0]))+2*shift*cubic);
                    tangent(5,mass[0]*h2[1]-mass[1]*h2[0],
                        2.*(product(mass[0]*h2[1],h[1])-product(mass[1]*h2[0],h[0])));
                } else {
                    for(int i=1;i<=2;++i) {
                        tangent(i+3,h[i]-h[0],h[i]*h[i]-h[0]*h[0]);
                        tangent(i+5,h2[i],2.*h2[i]*h[i]);
                    }
                    tangent(8,Z(0,-1)*h2[2],Z(0,-2)*h2[2]*h[2]);
                }
            }
            return true;
        }
        return false;
    }
};

#ifdef LCBININT_ASTRO_VECTOR
#pragma GCC push_options
#pragma GCC target("avx512f")
#pragma GCC optimize("fp-contract=off")
enum class Ring { octagon, hexagon, squares };
struct SquareRule {
    double inner,outer,inner_weight,outer_weight,inner_check,outer_check;
};

// A lane follows one source offset through all images. The six-spoke rule
// uses a spare lane for the centre tangent. Do not reduce until Newton
// convergence, parity and root separation have passed at every offset.
template<Ring shape=Ring::octagon,int N,int L,int D>
bool packed_ring(const Lens<L>& lens,const Z* images,const InverseMap* maps,
                 int count,Z source,double rho,double radius,
                 double weight,Packet<N,D>& integral,Packet<N,D>& alternating,Z rotation,
                 Packet<N,D>& center,SquareRule rule={}) {
    using namespace packed;
    constexpr double u=.7071067811865475244,v=.866025403784438647;
    constexpr bool hex=shape==Ring::hexagon;
    C offset=radius*(hex
        ? C(V{1,.5,-.5,-1,-.5,.5,0,0},V{0,v,v,0,-v,-v,0,0})
        : C(V{1,0,-1,0,u,-u,-u,u},V{0,1,0,-1,u,u,-u,-u}));
    if constexpr(shape==Ring::squares) {
        const double l=rule.inner,h=rule.outer;
        offset=C(V{l,0,-l,0,h,0,-h,0},V{0,l,0,-l,0,h,0,-h});
    }
    if(rotation.imag()!=0.)offset=C(rotation)*offset;
    const C delta=rho*offset,w=C(source)+delta;
    C roots[10];
    V result[D*(N+1)]{};
    for(int i=0;i<count;++i) {
        const auto& map=maps[i];
        C guess=map.inverse_det*(delta-C(map.shear)*conj(delta));
        // Second-order inverse-map predictor. The unmodified Newton
        // residual still determines convergence at every offset.
        const C correction=C(map.cubic)*conj(guess)*conj(guess);
        guess=guess+map.inverse_det*(correction-C(map.shear)*conj(correction));
        C z=C(images[i])+guess;
        for(int step=0;;++step) {
            if(step==8)return false;
            C h[L],square[L],g=z-w,k{};
            for(int j=0;j<L;++j) {
                h[j]=inv_conj(z-C(lens.pole[j]));
                const auto mh=lens.mass[j]*h[j];
                square[j]=mh*h[j];
                g=g-mh;
                k=k+square[j];
            }
            const V det=1.-norm(k),inv=1./det;
            const C dz=(g-k*conj(g))*inv;
            const auto active=_mm512_cmp_pd_mask(norm(dz),1.e-29*(1.+norm(z)),_CMP_NLT_UQ);
            if(active) {
                z.x=_mm512_mask_sub_pd(z.x,active,z.x,dz.x);
                z.y=_mm512_mask_sub_pd(z.y,active,z.y,dz.y);
                continue;
            }
            if(!positive((map.inverse_det<0?-det:det)-1.e-13))return false;
            for(int j=0;j<i;++j)if(!positive(norm(z-roots[j])-1.e-28))return false;
            roots[i]=z;
            const V mu=_mm512_abs_pd(inv);
            const C pos=D==6?z-C(source):z;
            result[0]+=mu;result[1]+=mu*pos.x;result[2]+=mu*pos.y;
            if constexpr(D==6) {
                result[3]+=mu*pos.x*pos.x;
                result[4]+=mu*pos.x*pos.y;
                result[5]+=mu*pos.y*pos.y;
            }
            if constexpr(N) {
                C cubic{},rhs[N]{},dk[N]{};
                C cubes[L];
                for(int j=0;j<L;++j) {
                    const auto t=square[j];
                    cubes[j]=C(_mm512_fmsub_pd(t.x,h[j].x,t.y*h[j].y),
                               _mm512_fmadd_pd(t.x,h[j].y,t.y*h[j].x));
                    cubic=cubic+cubes[j];
                }

                if constexpr(L==2) {
                    const double a=lens.mass[0],b=lens.mass[1],d=a*a;
                    const double shift=(lens.pole[0]-lens.pole[1]).real()*d;
                    rhs[3]=d*(h[1]-h[0])+shift*k;
                    dk[3]=d*(h[1]*h[1]-h[0]*h[0])+(2*shift)*cubic;
                    rhs[4]=a*square[1]-b*square[0];
                    dk[4]=2.*(a*cubes[1]-b*cubes[0]);
                } else {
                    for(int j=1;j<=2;++j) {
                        rhs[2+j]=h[j]-h[0];
                        dk[2+j]=h[j]*h[j]-h[0]*h[0];
                        rhs[4+j]=square[j];
                        dk[4+j]=2.*cubes[j];
                    }
                    rhs[7]=-1.*times_i(square[2]);
                    dk[7]=-1.*times_i(dk[6]);
                }
                const V factor=2.*inv*mu;
                const C response=2.*conj(k)*cubic;
                const V xx=(1.-k.x)*inv,yy=(1.+k.x)*inv,xy=-k.y*inv;
                #pragma GCC unroll 8
                for(int j=0;j<N;++j) {
                    if(j==2)continue;
                    const C tangent=j==0?C(xx,xy):j==1?C(xy,yy):
                        C(_mm512_fmadd_pd(xx,rhs[j].x,xy*rhs[j].y),_mm512_fmadd_pd(xy,rhs[j].x,yy*rhs[j].y));
                    const V dmu=factor*_mm512_fnmadd_pd(response.x,tangent.x,_mm512_fnmadd_pd(response.y,tangent.y,dot(k,dk[j])));
                    const int row=D*(j+1);
                    const V dx=mu*tangent.x,dy=mu*tangent.y;
                    const V mx=_mm512_fmadd_pd(dmu,pos.x,dx),my=_mm512_fmadd_pd(dmu,pos.y,dy);
                    result[row]+=dmu;
                    result[row+1]+=mx;
                    result[row+2]+=my;
                    if constexpr(D==6) {
                        result[row+3]=_mm512_fmadd_pd(pos.x,mx+dx,result[row+3]);
                        result[row+4]=_mm512_fmadd_pd(pos.y,mx,_mm512_fmadd_pd(pos.x,dy,result[row+4]));
                        result[row+5]=_mm512_fmadd_pd(pos.y,my+dy,result[row+5]);
                    }
                }
            }
            break;
        }
    }
    // A disk radius change translates each sampled source along its
    // own offset. Contract the two source tangents once per direction.
    if constexpr(N)for(int k=0;k<D;++k)
        result[k+3*D]=_mm512_fmadd_pd(offset.x,result[k+D],offset.y*result[k+2*D]);
    if constexpr(N) {
        // Reduce all moments in a row at once. Unpack adjacent moments
        // into even/odd spokes before transposing the four lane pairs.
        constexpr int mask=(1<<D)-1;
        for(int j=0;j<D*(N+1);j+=D) {
            V f[8];
            transpose<D>(result+j,f);
            V x,y;
            if constexpr(hex) {
                const V even=f[0]+f[2]+f[4],odd=f[1]+f[3]+f[5];
                _mm512_mask_storeu_pd(&center.v[j],mask,f[6]);
                x=(1-weight)*f[6]+weight/6*(even+odd);
                y=weight/3*even;
            } else {
                x=_mm512_maskz_loadu_pd(mask,&integral.v[j]);
                if constexpr(shape==Ring::squares) {
                    const V a=(f[0]+f[2])+(f[1]+f[3]),b=(f[4]+f[6])+(f[5]+f[7]);
                    x+=rule.inner_weight*a+rule.outer_weight*b;
                    y=_mm512_maskz_loadu_pd(mask,&alternating.v[j]);
                    y+=rule.inner_check*a+rule.outer_check*b;
                } else {
                    x+=weight/8*(((f[0]+f[4])+(f[2]+f[6]))+((f[1]+f[5])+(f[3]+f[7])));
                }
            }
            _mm512_mask_storeu_pd(&integral.v[j],mask,x);
            if constexpr(shape!=Ring::octagon)_mm512_mask_storeu_pd(&alternating.v[j],mask,y);
        }
        return true;
    }
    for(int j=0;j<D*(N+1);++j) {
        const V f=result[j];
        if constexpr(hex) {
            const double even=f[0]+f[2]+f[4],odd=f[1]+f[3]+f[5];
            integral[j]+=weight/6*(even+odd);
            alternating[j]+=weight/3*even;
        } else integral[j]+=weight/8*_mm512_reduce_add_pd(f);
    }
    return true;
}
// Normalize and compare disk rules by row. Lanes are flux, x, y, xx, xy, yy.
enum class Estimate { hexagon, squares, independent };
template<Estimate mode,int N,int D>
bool packed_accept(Packet<N,D>& out, const Packet<N,D>& high,const Packet<N,D>& reference,
                   Z source,double tol,double tangent_factor,
                   const Packet<N,D>* alternating=nullptr,double weight=0.,double rho=0.) {
    using namespace packed;
    if(!(high.v[0]>0.) || !std::isfinite(high.v[0]) ||
       !(reference.v[0]>0.) || !std::isfinite(reference.v[0]))return false;
    constexpr int mask=(1<<D)-1;
    constexpr int tensor=0b111000;
    const V translation=D==6? V{0,source.real(),source.imag(),0,0,0,0,0} : V{};
    const V threshold=mode==Estimate::hexagon?_mm512_set1_pd(.25*std::sqrt(tol)):V{};
    const V cw=_mm512_set1_pd(1-weight);
    V mu{},alt_mu{},raw{},alt_raw{},a{},b{},alt_a{},alt_b{};
    unsigned rejected=0;
    // Gather centroid pairs (x,x), (x,y), (y,y) for centering Q.
    const auto ia=_mm512_setr_epi64(0,0,0,1,1,2,0,0);
    const auto ib=_mm512_setr_epi64(0,0,0,1,2,2,0,0);
    #pragma GCC unroll 9
    for(int row=0;row<=N;++row) {
        const int k=row*D;
        const V hi=_mm512_maskz_loadu_pd(mask,&high.v[k]);
        const V mid=_mm512_maskz_loadu_pd(mask,&reference.v[k]);
        V lo=mid;
        if constexpr(mode==Estimate::hexagon) {
            const V alt=_mm512_maskz_loadu_pd(mask,&alternating->v[k]);
            const auto small=_mm512_cmp_pd_mask(_mm512_abs_pd(hi-mid),threshold*(1.+_mm512_abs_pd(hi)),_CMP_LT_OQ);
            lo=_mm512_mask_mov_pd(mid,small,alt+cw*mid);
            // The radius row uses the disk correction as in the scalar rule.
            if(row==3)lo=(2.*(_mm512_maskz_loadu_pd(mask,high.v.data())-
                               _mm512_maskz_loadu_pd(mask,reference.v.data())))/rho;
        }
        const V f=_mm512_permutexvar_pd(_mm512_setzero_si512(),hi);
        const V g=_mm512_permutexvar_pd(_mm512_setzero_si512(),lo);
        V x,y;
        if(!row) {
            mu=1./f; alt_mu=1./g;
            raw=hi*mu; alt_raw=lo*alt_mu;
            x=raw; y=alt_raw;
            if constexpr(D==6) {
                a=_mm512_permutexvar_pd(ia,x); b=_mm512_permutexvar_pd(ib,x);
                alt_a=_mm512_permutexvar_pd(ia,y); alt_b=_mm512_permutexvar_pd(ib,y);
                x=_mm512_mask_sub_pd(x,tensor,x,a*b)+translation;
                y=_mm512_mask_sub_pd(y,tensor,y,alt_a*alt_b)+translation;
            }
        } else {
            x=_mm512_fnmadd_pd(raw,f,hi)*mu;
            y=_mm512_fnmadd_pd(alt_raw,g,lo)*alt_mu;
            if constexpr(D==6) {
                const V dx=_mm512_permutexvar_pd(ia,x),dy=_mm512_permutexvar_pd(ib,x);
                const V ex=_mm512_permutexvar_pd(ia,y),ey=_mm512_permutexvar_pd(ib,y);
                x=_mm512_mask_sub_pd(x,tensor,x-dx*b,a*dy);
                y=_mm512_mask_sub_pd(y,tensor,y-ex*alt_b,alt_a*ey);
            }
        }
        x=_mm512_mask_mov_pd(x,1,f);
        y=_mm512_mask_mov_pd(y,1,g);
        V err=2.*_mm512_abs_pd(x-y);
        if constexpr(mode==Estimate::squares) {
            // Shared square nodes can cancel an individual component.
            // Compare the centroid norm and Frobenius norm of Q instead.
            const V sq=err*err;
            const V lhs=_mm512_permutexvar_pd(_mm512_setr_epi64(0,1,1,3,3,3,0,0),sq);
            const V rhs=_mm512_permutexvar_pd(_mm512_setr_epi64(0,2,2,5,5,5,0,0),sq);
            V total=lhs+rhs;
            if constexpr(D==6) {
                const V xy=_mm512_permutexvar_pd(_mm512_set1_epi64(4),sq);
                total=_mm512_mask_add_pd(total,tensor,total,2.*xy);
            }
            err=_mm512_mask_sqrt_pd(err,mask-1,total);
        }
        const V budget=(row?tangent_factor*tol:.125*tol)*(1.+_mm512_abs_pd(x));
        rejected|=_mm512_mask_cmp_pd_mask(mask,err,budget,_CMP_NLE_UQ);
        _mm512_mask_storeu_pd(&out.v[k],mask,x);
        _mm512_mask_storeu_pd(&out.error[k],mask,err);
    }
    return !rejected;
}

#pragma GCC pop_options
#endif

template<int N,int L,int D>
bool smooth(const double* x,double c,double tol,Work& work,Packet<N,D>& out) {
    const double rho=x[2],distance=5*rho;
    int expected=-1;
    double clearance=0.;
    bool near=false;
    ImageSeeds* seeds=rho>0. ? work.seeds : nullptr;
    bool connected=false;
    // Require clearance of five source radii for the cheapest rules.
    // Below that, compare independent, higher-order rules only when
    // the entire disk plus a 60 percent margin is known to be clear.
    constexpr double reach=1.6;
    if(rho>0.) {
        if constexpr(L==2) {
            auto& tree=magnification::detail::angular_binary_caustic_trees().exact;
            if(seeds && (seeds->count==3 || seeds->count==5) && seeds->lens[0]==x[3]) {
                connected=seeds->lens[1]==x[4];
                if(!connected && std::abs(seeds->lens[1]-x[4])<=.002*x[4]) {
                    // Reuse a continuous enclosure in separation while the
                    // orbit stays inside it. Fall back to a fixed lens proof
                    // whenever the wider interval is inconclusive.
                    auto& orbit=magnification::detail::astrometric_orbital_caustic_tree();
                    const double width=std::min(.008*x[4],16.*std::abs(x[4]-seeds->lens[1]));
                    clearance=orbit.clearance(x[4],x[3],{x[0],x[1]},distance,width);
                    connected=clearance>distance && orbit.covers_separation(seeds->lens[1]);
                }
            }
            if(!(clearance>distance))
                clearance=tree.clearance(x[4],x[3],{x[0],x[1]},distance,0.);
            near=!(clearance>distance);
            if(near) {
                clearance=tree.clearance(x[4],x[3],{x[0],x[1]},reach*rho,0.);
                if(!(clearance>reach*rho))return false;
            }
        } else {
            auto proof=triple_clearance(x,distance);
            if(!(proof.first>distance)) {
                near=true;
                proof=triple_clearance(x,reach*rho);
                if(!(proof.first>reach*rho))return false;
            }
            expected=proof.second;
            clearance=proof.first;
            // Require the independent winding count, identical masses and
            // poles, and a caustic-free disk containing the previous source.
            connected=seeds && expected>=4 && expected<=10 && seeds->count==expected &&
                      std::equal(seeds->lens.begin(),seeds->lens.end(),x+3);
        }
    }
    const Lens<L> lens(x);
    magnification::PointSourceMagnifier point;
    std::array<Z,10> images{};
    std::array<InverseMap,10> maps{};
    int count=0;
    const Z source(x[0],x[1]);
    bool warm=false;
    auto cold=[&] {
        count=0;
        if constexpr(L==2) {
            const auto origin=lens.pole[x[3]<1?1:0];
            for(const auto& im:point.binary_image_candidates(x[4],x[3],{x[0],x[1]}))
                if(im.physical)images.at(count++)=origin+Z(im.position.x,im.position.y);
        } else {
            model::TripleLensGeometry g;
            g.masses=lens.mass;
            for(int i=0;i<L;++i)g.lens_positions[i]={lens.pole[i].real(),lens.pole[i].imag()};
            for(const auto& im:point.triple_image_candidates(g,{x[0],x[1]},std::max(0,expected)))
                if(im.physical)images.at(count++)={im.position.x,im.position.y};
        }
    };
    if(connected) {
        const Z step=source-seeds->source;
        // Keep a margin inside the certified disk. The absolute cap only
        // limits the displacement of the Newton proposals.
        constexpr double limit=L==2?.05:.1;
        if(std::norm(step)<std::min(limit*limit,.81*clearance*clearance)) {
            count=seeds->count;
            for(int i=0;i<count;++i) {
                maps[i]={seeds->shear[i],{},seeds->inverse_det[i]};
                images[i]=seeds->image[i]+maps[i].displacement(step);
            }
            warm=true;
        }
    }
    if(!warm)cold();
    if(count<L+1 || (expected>0 && expected!=count))return false;
    auto sample=[&](Z offset,auto& p,bool center=false) {
        work.count();
        int parity=0;
        std::array<Z,10> roots;
        const Z delta=rho*offset;
        for(int i=0;i<count;++i) {
            roots[i]=images[i]+maps[i].displacement(delta);
            if(!lens.image(roots[i],source+delta,offset,p,parity,
                           center?&maps[i]:nullptr,maps[i].inverse_det,source,N!=0))return false;
            if(center && warm) {
                const double det_inv=maps[i].inverse_det;
                if(std::signbit(det_inv)!=std::signbit(seeds->inverse_det[i]) ||
                   std::abs(det_inv)>1.e7)return false;
                for(int j=0;j<i;++j)
                    if(std::norm(roots[i]-roots[j])<1.e-18*(1+std::norm(roots[i])))return false;
            }
            if(center)images[i]=roots[i];
            for(int j=0;j<i;++j)if(std::norm(roots[i]-roots[j])<1e-28)return false;
        }
        return parity==L-1;
    };
    auto centre_sample=[&](auto& packet) {
        if(sample(0.,packet,true))return true;
        if(warm) {
            // Discard every partial contribution before a fresh root solve.
            warm=false;
            cold();
            maps={};
            packet={};
            return count>=L+1 && (expected<=0 || expected==count) && sample(0.,packet,true);
        }
        return false;
    };
#ifdef LCBININT_ASTRO_VECTOR
    const bool packed_partials=N!=0 && packed::available();
    const bool squares=packed_partials && !near && rho*rho>.25*tol;
#else
    constexpr bool squares=false;
#endif
    Packet<N,D> center;
#ifdef LCBININT_ASTRO_VECTOR
    // The unused hexagon lane will supply the centre derivatives.
    if(packed_partials && !near && rho && !squares) {
        Packet<0,D> base;
        if(!centre_sample(base))return false;
    } else
#endif
    if(!centre_sample(center))return false;
    if(seeds && (L==3 || count==3 || count==5)) {
        seeds->count=count;
        seeds->source=source;
        std::copy_n(x+3,L==2?2:5,seeds->lens.begin());
        for(int i=0;i<count;++i) {
            seeds->image[i]=images[i];
            seeds->shear[i]=maps[i].shear;
            seeds->inverse_det[i]=maps[i].inverse_det;
        }
    }
    auto finish=[&](Packet<N,D>& p) {
        // Smooth errors come from comparing complete normalized disk rules.
        normalize<false>(p);
        if constexpr(D==6) {
            p[1]+=source.real();
            p[2]+=source.imag();
        }
    };
    if(!rho) {
        out=center;
        finish(out);
        return true;
    }
    // Two Gaussian radii in squared radius, exact through degree seven
    // with eight equally spaced angles. A separate degree-five rule
    // supplies a conservative defect estimate, including every tangent.
    const double scale=1/(1-c/3);
    const double m1=((1-c)/2+c*4/15)*scale,m2=((1-c)/3+c*16/105)*scale;
    const double m3=((1-c)/4+c*32/315)*scale;
    Packet<N,D> alternating;
    auto ring=[&](Packet<N,D>& integral,double radius,double weight,int n,Z rotation=1.) {
#ifdef LCBININT_ASTRO_VECTOR
        if(packed::available()) {
            work.count(n);
            if(n==6)return packed_ring<Ring::hexagon>(lens,images.data(),maps.data(),count,source,rho,
                radius,weight,integral,alternating,rotation,center);
            return packed_ring(lens,images.data(),maps.data(),count,source,rho,
                               radius,weight,integral,alternating,rotation,center);
        }
#endif
        constexpr double u=.7071067811865475244;
        constexpr Z unit[]={{1,0},{0,1},{-1,0},{0,-1},{u,u},{-u,u},{-u,-u},{u,-u}};
        constexpr double v=.866025403784438647;
        constexpr Z hex[]={{1,0},{.5,v},{-.5,v},{-1,0},{-.5,-v},{.5,-v}};
        for(int i=0;i<n;++i) {
            Packet<N,D> p;
            Z offset=radius*(n==6?hex[i]:unit[i]);
            offset*=rotation;
            if(!sample(offset,p))return false;
            integral.add(p,weight/n);
            if(n==6 && !(i%2))alternating.add(p,weight/3);
        }
        return true;
    };
    auto accept=[&](Packet<N,D> hi,Packet<N,D> lo,double tangent_factor=1.) {
#ifdef LCBININT_ASTRO_VECTOR
        if constexpr(N)if(packed_partials) {
            if(!packed_accept<Estimate::independent>(out,hi,lo,source,tol,tangent_factor))
                return false;
            work.method=Method::disk;
            return true;
        }
#endif
        finish(hi);finish(lo);
        for(size_t i=0;i<hi.v.size();++i) {
            hi.error[i]=2*std::abs(hi[i]-lo[i]);
            // Guard the value against accidental angular cancellation in
            // the lower rules, independently of which tangents were requested.
            const double budget=i<D?.125*tol:tangent_factor*tol;
            if(!(hi.error[i]<=budget*(1+std::abs(hi[i]))))return false;
        }
        out=hi;
        work.method=Method::disk;
        return true;
    };
    Packet<N,D> low;
    Packet<N,D> high;
#ifdef LCBININT_ASTRO_VECTOR
    if constexpr(N)if(squares) {
        // For larger disks skip the hexagon. Axial and diagonal squares
        // each match half of m1..m3 using a two-point rule for u I(u),
        // u=r^2. Opposite fourth harmonics cancel through degree seven.
        // Separate outer radii keep the two rules distinct and positive
        // over the full range of linear limb coefficients.
        const double mean=m2/m1,variance=m3/m1-mean*mean;
        const double outer[2]={mean+1.05*variance/(1-mean),.995};
        const double inner[2]={mean-variance/(outer[0]-mean),mean-variance/(outer[1]-mean)};
        double remainder=1,other=1;
        for(int j=0;j<2;++j) {
            const double l=inner[j],h=outer[j];
            const double a=.5*m1*(h-mean)/((h-l)*l),b=.5*m1*(mean-l)/((h-l)*h);
            // Transfer 8% of m1 between orientations while preserving
            // each m2. This gives a degree-five check on the same images.
            const double t=(j?1:-1)*.08*m1;
            const double v=a+t*h/(l*(h-l)),w=b-t*l/(h*(h-l));
            const SquareRule rule={std::sqrt(l),std::sqrt(h),a*.25,b*.25,v*.25,w*.25};
            remainder-=a+b;other-=v+w;
            work.count(8);
            const Z rotation=j?Z(.7071067811865475244,.7071067811865475244):Z(1.);
            if(!packed_ring<Ring::squares>(lens,images.data(),maps.data(),count,source,rho,
                                           1.,1.,high,low,rotation,center,rule))return false;
        }
        high.add(center,remainder);low.add(center,other);
        if(packed_accept<Estimate::squares>(out,high,low,source,tol,.25)) {
            work.method=Method::disk;
            return true;
        }
    }
#endif
    if(!near && !squares) {
        const double weight=m1*m1/m2;
        low.add(center,1-weight);
        if(!ring(low,std::sqrt(m2/m1),weight,6))return false;
#ifdef LCBININT_ASTRO_VECTOR
        if(packed_partials) {
            if constexpr(N)if(packed_accept<Estimate::hexagon>(out,low,center,source,tol,1.,&alternating,weight,rho)) {
                work.method=Method::disk;
                return true;
            }
        } else
#endif
        {
            Packet<N,D> reference=center;
            // The centre has zero radius derivative. Compare the transported
            // derivative to the quadratic term inferred from the disk correction.
            if constexpr(N)for(int i=0;i<D;++i)reference[3*D+i]=2*(low[i]-reference[i])/rho;
            // Alternate vertices of the hexagon form an embedded rule exact
            // through degree two. Its first missed harmonic is cubic. Retain
            // the centre comparison for radius and for appreciable corrections.
            alternating.add(center,1-weight);
            for(size_t i=0;i<low.v.size();++i) {
                if(i>=3*D && i<4*D)continue;
                const double scale=1+std::abs(low[i]);
                if(std::abs(low[i]-reference[i])<.25*std::sqrt(tol)*scale)
                    reference[i]=alternating[i];
            }
            if(accept(low,reference))return true;
        }
    }
    if(!squares) {
        const double sum=(m3-m1*m2)/(m2-m1*m1);
        const double gap=std::sqrt(sum*sum-4*(sum*m1-m2));
        const double u1=(sum-gap)*.5,u2=(sum+gap)*.5,w=(m1-u1)/gap;
        if(!ring(high,std::sqrt(u1),1-w,8) || !ring(high,std::sqrt(u2),w,8))return false;
        if(!near && accept(high,low))return true;
    }
    // Gauss-Radau in squared radius, reusing the centre. The two
    // nonzero radii integrate u times every cubic with these moments.
    const double m4=((1-c)/5+c*256/3465)*scale;
    const double ss=(m4*m1-m3*m2)/(m3*m1-m2*m2);
    const double gap2=std::sqrt(ss*ss-4*(ss*m2-m3)/m1);
    const double a=.5*(ss-gap2),b=.5*(ss+gap2);
    const double wa=(b*m1-m2)/(a*gap2),wb=(m2-a*m1)/(b*gap2);
    Packet<N,D> fine;
    fine.add(center,1-wa-wb);
    constexpr Z half_step(.923879532511286757,.382683432365089772); // pi/8
    // One inner octagon and two outer octagons integrate through degree
    // nine if the angular mode eight vanishes. With the inner phase pi/8,
    // solve wb*b^4*cos(8 theta) = wa*a^4 by three half-angle steps.
    if constexpr(N) {
        if(!ring(fine,std::sqrt(a),wa,8,half_step))return false;
        const double r=a/b,r2=r*r;
        const double cosine=wa/wb*r2*r2;
        const double cos4=std::sqrt(.5*(1+cosine)),cos2=std::sqrt(.5*(1+cos4));
        const Z tilt(std::sqrt(.5*(1+cos2)),std::sqrt(.5*(1-cos2)));
        if(!ring(fine,std::sqrt(b),.5*wb,8,tilt) ||
           !ring(fine,std::sqrt(b),.5*wb,8,std::conj(tilt)))return false;
    } else {
        for(Z rotation:{Z(.980785280403230449,.195090322016128268),
                        Z(.831469612302545237,.555570233019602225)})
            if(!ring(fine,std::sqrt(a),.5*wa,8,rotation) ||
               !ring(fine,std::sqrt(b),.5*wb,8,rotation))return false;
    }
    // Near a caustic the two ring rules can cancel part of the
    // leading radius derivative defect. Require extra margin here.
    // The hexagon can show a large disk correction even when the
    // next two rules accidentally agree. In that case require the
    // independent three-ring check before accepting a value.
    const bool large_correction=!N && !near &&
        std::abs(high[0]-low[0])>.125*std::sqrt(tol)*(1+std::abs(high[0]));
    if(!large_correction && accept(fine,high,near?.5:1.))return true;
    // Use a second Radau rule with three nonzero radii. In u=r^2
    // its cubic is orthogonal to 1,u,u^2 for the measure u I(u) du.
    // This preserves degree six in u, including for linear limb darkening.
    const double m5=((1-c)/6+c*512/9009)*scale,m6=((1-c)/7+c*2048/45045)*scale;
    const double xx=m3*m1-m2*m2,xy=m4*m1-m3*m2,yy=m5*m1-m3*m3;
    const double xz=m5*m1-m4*m2,yz=m6*m1-m4*m3,det=xx*yy-xy*xy;
    const double A=(xz*xy-yz*xx)/det,B=(yz*xy-xz*yy)/det,C=-(m4+A*m3+B*m2)/m1;
    double nodes[]={.18,.55,.89};
    for(auto& z:nodes) {
        for(int i=0;i<6;++i)
            z-=(((z+A)*z+B)*z+C)/((3*z+2*A)*z+B);
        if(!(z>0 && z<1 && std::abs(((z+A)*z+B)*z+C)<1e-14))return false;
    }
    if(!(nodes[0]<nodes[1] && nodes[1]<nodes[2]))return false;
    Packet<N,D> deep;
    double remainder=1;
    for(int j=0;j<3;++j) {
        const double z=nodes[j],x=nodes[(j+1)%3],y=nodes[(j+2)%3];
        const double weight=(m3-(x+y)*m2+x*y*m1)/(z*(z-x)*(z-y));
        if(!(weight>0))return false;
        remainder-=weight;
        // Sixteen spokes already cover degree thirteen. Resolve the
        // outermost ring more finely where the image varies fastest.
        if(N && j<2) {
            if(!ring(deep,std::sqrt(z),weight/2,8) ||
               !ring(deep,std::sqrt(z),weight/2,8,half_step))return false;
            continue;
        }
        for(Z rotation:{Z(1.),Z(.965925826289068287,.258819045102520762),Z(.866025403784438647,.5)})
            if(!ring(deep,std::sqrt(z),weight/3,8,rotation))return false;
    }
    if(!(remainder>0))return false;
    deep.add(center,remainder);
    return accept(deep,fine);
}
}

template<int N,int L,int D> Packet<N,D> evaluate(const double* x,double c,double tol,Work& work,bool exact) {
    const algebraic_boundary::ScopedNoFlushDenormals guard;
    for(int i=0;i<(L==2?5:8);++i)if(!std::isfinite(x[i]))throw std::invalid_argument("nonfinite geometry");
    if(x[2]<0 || x[3]<=0 || x[4]<=0 || (L==3 && (x[3]+x[4]>=1 || x[5]<=0 ||
       (x[7]==0 && (x[6]==0 || x[6]==x[5])))))throw std::invalid_argument("invalid astrometric geometry");
    Packet<N,D> out;
    if((!exact || !x[2]) && smooth<N,L>(x,c,tol,work,out))return out;
    if(!x[2])throw std::runtime_error("unresolved point images");
    auto disk=[&](double target) {
        if constexpr(L==2)return binary_disk<N,D>(x,c,target,work);
        else return triple_disk<N>(x,c,target,work);
    };
    const double target=std::min(1.e-6,.01*tol);
    if constexpr(L==2 && N) {
        try {
            out=disk(target);
        } catch(const std::runtime_error&) {
            // At a narrow limb the radial tangent can lose precision
            // even though the brightness integral is well resolved.
            // Retry just the primal within the same quadrature budget.
            const auto primal=evaluate<0,2,D>(x,c,tol,work,true);
            std::copy_n(primal.v.begin(),D,out.v.begin());
            std::copy_n(primal.error.begin(),D,out.error.begin());
            std::fill(out.v.begin()+D,out.v.end(),std::numeric_limits<double>::quiet_NaN());
            std::fill(out.error.begin()+D,out.error.end(),std::numeric_limits<double>::infinity());
            work.regular=false;
            return out;
        }
    } else out=disk(target);
    // The quotient can magnify the local defects, especially for small
    // sources. Reintegrate only if the final estimated budget was missed.
    auto missed=[&](const Packet<N,D>& result) {
        size_t i=0;
        while(i<result.v.size() &&
              result.error[i]<=tol*(1+std::abs(result.v[i])))++i;
        return i;
    };
    size_t failed=missed(out);
    if(failed==out.v.size())return out;
    // A tighter tangent integral cannot resolve an uncertified contact.
    if constexpr(L==2 && N)if(failed>=D && !work.regular)return out;
    // Triple limb integration can exhaust the shared node budget if
    // the first retry jumps straight to a 200-fold tighter tolerance.
    for(double factor:{.1,.005}) {
        if constexpr(L==2)if(factor==.1)continue;
        try {
            auto next=disk(target*factor);
            const size_t pending=missed(next);
            if(pending==next.v.size())return next;
            if(pending>=D || failed<D) {
                out=next;
                failed=pending;
            }
        } catch(const std::runtime_error&) {
            // An exhausted tangent retry must not discard converged
            // values. Keep the original errors and reject the tangent.
            if(failed<D)throw;
            work.regular=false;
            break;
        }
    }
    return out;
}
template Packet<0> evaluate<0,2>(const double*,double,double,Work&,bool);
template Packet<5> evaluate<5,2>(const double*,double,double,Work&,bool);
template Packet<0> evaluate<0,3>(const double*,double,double,Work&,bool);
template Packet<8> evaluate<8,3>(const double*,double,double,Work&,bool);
template Packet<0,6> evaluate<0,2,6>(const double*,double,double,Work&,bool);
template Packet<5,6> evaluate<5,2,6>(const double*,double,double,Work&,bool);
} // namespace lcbinint::astrometry
