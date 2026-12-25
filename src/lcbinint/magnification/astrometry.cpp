#include "astrometry.hpp"
#include "astrometry_vector.hpp"
#include "point_source_magnifier.hpp"
#include "binary_caustic_tree.hpp"

namespace lcbinint::astrometry {
std::pair<double,int> triple_clearance(const double*,double);
namespace {
struct InverseMap {
    Z shear{};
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
    template<int N,int D> bool image(Z& z,Z source,Z offset,Packet<N,D>& result,int& parity,InverseMap* predictor,double center_parity,Z origin) const {
        // Local inverse of the real 2x2 lens Jacobian. For disk samples
        // continue the centre images, avoiding another polynomial solve.
        for(int iteration=0;iteration<8;++iteration) {
            Z g=z-source,k{};
            std::array<Z,L> h,h2;
            for(int i=0;i<L;++i) {
                const Z d=z-pole[i];
                h[i]=d*(1/std::norm(d));
                h2[i]=mass[i]*h[i]*h[i];
                g-=mass[i]*h[i];
                k+=h2[i];
            }
            const double det=1-std::norm(k);
            if(!std::isfinite(det) || std::abs(det)<1e-13)return false;
            const double inv=1/det,mu=std::abs(inv);
            const Z step=(g-k*std::conj(g))*inv;
            if(!(std::norm(step)<1e-29*(1+std::norm(z)))){z-=step;continue;}
            if(predictor)*predictor={k,inv};
            else if((det<0)!=(center_parity<0))return false;
            parity+=det<0?1:-1;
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
                for(int i=0;i<L;++i)cubic+=h2[i]*h[i];
                auto tangent=[&](int j,Z rhs,Z dk) {
                    const Z dz=(rhs-k*std::conj(rhs))*inv;
                    dk-=2.*cubic*std::conj(dz);
                    const double dmu=2*inv*mu*std::real(std::conj(k)*dk);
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
                        d*(h[1]*h[1]-h[0]*h[0])+2*shift*cubic);
                    tangent(5,mass[0]*h2[1]-mass[1]*h2[0],
                        2.*(mass[0]*h2[1]*h[1]-mass[1]*h2[0]*h[0]));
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
// A lane follows one source offset through all images. The six-spoke rule
// uses a spare lane for the centre tangent. Do not reduce until Newton
// convergence, parity and root separation have passed at every offset.
template<int N,int L,int D>
bool packed_ring(const Lens<L>& lens,const Z* images,const InverseMap* maps,
                 int count,Z source,double rho,double radius,int n,
                 double weight,Packet<N,D>& integral,Packet<N,D>& alternating,Z rotation,Packet<N,D>& center) {
    using namespace packed;
    constexpr double u=.7071067811865475244,v=.866025403784438647;
    C offset=radius*(n==6
        ? C(V{1,.5,-.5,-1,-.5,.5,0,0},V{0,v,v,0,-v,-v,0,0})
        : C(V{1,0,-1,0,u,-u,-u,u},V{0,1,0,-1,u,u,-u,-u}));
    if(rotation.imag()!=0.)offset=C(rotation)*offset;
    const C delta=rho*offset,w=C(source)+delta;
    C roots[10];
    V result[D*(N+1)]{};
    for(int i=0;i<count;++i) {
        const auto& map=maps[i];
        C z=C(images[i])+map.inverse_det*(delta-C(map.shear)*conj(delta));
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
                for(int j=0;j<L;++j)cubic=cubic+square[j]*h[j];

                if constexpr(L==2) {
                    const double a=lens.mass[0],b=lens.mass[1],d=a*a;
                    const double shift=(lens.pole[0]-lens.pole[1]).real()*d;
                    rhs[3]=d*(h[1]-h[0])+shift*k;
                    dk[3]=d*(h[1]*h[1]-h[0]*h[0])+(2*shift)*cubic;
                    rhs[4]=a*square[1]-b*square[0];
                    dk[4]=2.*(a*square[1]*h[1]-b*square[0]*h[0]);
                } else {
                    for(int j=1;j<=2;++j) {
                        rhs[2+j]=h[j]-h[0];
                        dk[2+j]=h[j]*h[j]-h[0]*h[0];
                        rhs[4+j]=square[j];
                        dk[4+j]=2.*square[j]*h[j];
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
                        C(xx*rhs[j].x+xy*rhs[j].y,xy*rhs[j].x+yy*rhs[j].y);
                    const V dmu=factor*(dot(k,dk[j])-dot(response,tangent));
                    const int row=D*(j+1);
                    const V dx=mu*tangent.x,dy=mu*tangent.y;
                    const V mx=dx+dmu*pos.x,my=dy+dmu*pos.y;
                    result[row]+=dmu;
                    result[row+1]+=mx;
                    result[row+2]+=my;
                    if constexpr(D==6) {
                        result[row+3]+=pos.x*(mx+dx);
                        result[row+4]+=pos.y*mx+pos.x*dy;
                        result[row+5]+=pos.y*(my+dy);
                    }
                }
            }
            break;
        }
    }
    // A disk radius change translates each sampled source along its
    // own offset. Contract the two source tangents once per direction.
    if constexpr(N)for(int k=0;k<D;++k)
        result[k+3*D]=offset.x*result[k+D]+offset.y*result[k+2*D];
    for(int j=0;j<D*(N+1);++j) {
        const V f=result[j];
        if(n==6) {
            const double even=f[0]+f[2]+f[4],odd=f[1]+f[3]+f[5];
            if constexpr(N) {
                if(j>=D) {
                    center[j]=f[6];
                    integral[j]+=(1-weight)*f[6];
                }
            }
            integral[j]+=weight/6*(even+odd);
            alternating[j]+=weight/3*even;
        } else integral[j]+=weight/8*_mm512_reduce_add_pd(f);
    }
    return true;
}
#pragma GCC pop_options
#endif

template<int N,int L,int D>
bool smooth(const double* x,double c,double tol,Work& work,Packet<N,D>& out) {
    const double rho=x[2],distance=5*rho;
    int expected=-1;
    double clearance=0.;
    bool near=false;
    // Require clearance of five source radii for the cheapest rules.
    // Below that, compare independent, higher-order rules only when
    // the entire disk plus a 60 percent margin is known to be clear.
    constexpr double reach=1.6;
    if(rho>0.) {
        if constexpr(L==2) {
            auto& tree=magnification::detail::angular_binary_caustic_trees().exact;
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
        }
    }
    const Lens<L> lens(x);
    magnification::PointSourceMagnifier point;
    std::array<Z,10> images{};
    std::array<InverseMap,10> maps{};
    int count=0;
    const Z source(x[0],x[1]);
    BinarySeeds* seeds=(L==2 && rho>0.) ? work.seeds : nullptr;
    bool warm=false;
    auto cold=[&] {
        count=0;
        const auto origin=lens.pole[x[3]<1?1:0];
        for(const auto& im:point.binary_image_candidates(x[4],x[3],{x[0],x[1]}))
            if(im.physical)images.at(count++)=origin+Z(im.position.x,im.position.y);
    };
    if constexpr(L==2) {
        // The entire source step must fit inside the certified clearance
        // disk. At fixed lens geometry this preserves the image count.
        if(seeds && (seeds->count==3 || seeds->count==5) &&
           seeds->q==x[3] && seeds->s==x[4]) {
            const Z step=source-seeds->source;
            if(std::norm(step)<std::min(.0025,.81*clearance*clearance)) {
                count=seeds->count;
                for(int i=0;i<count;++i) {
                    maps[i]={seeds->shear[i],seeds->inverse_det[i]};
                    images[i]=seeds->image[i]+maps[i].displacement(step);
                }
                warm=true;
            }
        }
        if(!warm)cold();
    } else {
        model::TripleLensGeometry g;
        g.masses=lens.mass;
        for(int i=0;i<L;++i)g.lens_positions[i]={lens.pole[i].real(),lens.pole[i].imag()};
        for(const auto& im:point.triple_images(g,{x[0],x[1]}))
            images.at(count++)={im.position.x,im.position.y};
    }
    if(count<L+1 || (expected>0 && expected!=count))return false;
    auto sample=[&](Z offset,auto& p,bool center=false) {
        work.count();
        int parity=0;
        std::array<Z,10> roots;
        const Z delta=rho*offset;
        for(int i=0;i<count;++i) {
            roots[i]=images[i]+maps[i].displacement(delta);
            if(!lens.image(roots[i],source+delta,offset,p,parity,
                           center?&maps[i]:nullptr,maps[i].inverse_det,source))return false;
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
            return count>=3 && sample(0.,packet,true);
        }
        return false;
    };
    Packet<N,D> center;
#ifdef LCBININT_ASTRO_VECTOR
    // The unused hexagon lane will supply the centre derivatives.
    if(N && !near && rho && packed::available()) {
        Packet<0,D> base;
        if(!centre_sample(base))return false;
        std::copy_n(base.v.begin(),D,center.v.begin());
    } else
#endif
    if(!centre_sample(center))return false;
    if(seeds && (count==3 || count==5)) {
        seeds->count=count;
        seeds->source=source;
        seeds->q=x[3];
        seeds->s=x[4];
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
            return packed_ring(lens,images.data(),maps.data(),count,source,rho,radius,n,weight,integral,alternating,rotation,center);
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
    if(!near) {
        const double weight=m1*m1/m2;
        low.add(center,1-weight);
        if(!ring(low,std::sqrt(m2/m1),weight,6))return false;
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
    const double sum=(m3-m1*m2)/(m2-m1*m1);
    const double gap=std::sqrt(sum*sum-4*(sum*m1-m2));
    const double u1=(sum-gap)*.5,u2=(sum+gap)*.5,w=(m1-u1)/gap;
    Packet<N,D> high;
    if(!ring(high,std::sqrt(u1),1-w,8) || !ring(high,std::sqrt(u2),w,8))return false;
    if(!near && accept(high,low))return true;
    // Gauss-Radau in squared radius, reusing the centre. The two
    // nonzero radii integrate u times every cubic with these moments.
    const double m4=((1-c)/5+c*256/3465)*scale;
    const double ss=(m4*m1-m3*m2)/(m3*m1-m2*m2);
    const double gap2=std::sqrt(ss*ss-4*(ss*m2-m3)/m1);
    const double a=.5*(ss-gap2),b=.5*(ss+gap2);
    const double wa=(b*m1-m2)/(a*gap2),wb=(m2-a*m1)/(b*gap2);
    Packet<N,D> fine;
    fine.add(center,1-wa-wb);
    // Half-step rotation keeps these nodes distinct from the coarse ring.
    for(Z rotation:{Z(.980785280403230449,.195090322016128268),
                    Z(.831469612302545237,.555570233019602225)})
        if(!ring(fine,std::sqrt(a),.5*wa,8,rotation) ||
           !ring(fine,std::sqrt(b),.5*wb,8,rotation))return false;
    // Near a caustic the two ring rules can cancel part of the
    // leading radius derivative defect. Require extra margin here.
    if(accept(fine,high,near?.5:1.))return true;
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
    out=disk(target);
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
