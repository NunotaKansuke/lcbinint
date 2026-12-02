#pragma once
#include "geometry.hpp"
// Reuse the incumbent outward arithmetic and floating-point environment gate.
// No D14 polynomial, root solver or support planner is executed here.
#include "interval.hpp"
#include "radial_polynomial.hpp"
#include "physical_jet.hpp"
#include "point_polynomial.hpp"
#include <optional>
#include <memory>
#include <vector>
#include <boost/container/small_vector.hpp>

#if defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize ("no-fast-math","fp-contract=off")
#endif
namespace lcbinint::algebraic_boundary::triple {
namespace angular_detail {
namespace enclosure=interval_detail;
template<class T> using I=enclosure::Interval<T>;
template<class T> using Polynomial=std::array<I<T>,7>;
// The degree-six angular and degree-eight surface transforms repeatedly
// request the same exact integers. Keep their hot range division-free.
inline constexpr auto ordinary_binomials=[]() constexpr {
    std::array<std::array<int,17>,17> table{};
    for(int n=0;n<=16;++n){table[n][0]=table[n][n]=1;
        for(int k=1;k<n;++k)table[n][k]=table[n-1][k-1]+table[n-1][k];}
    return table;
}();
inline int choose(int n,int k) {
    if(n>=0 && n<=16 && k>=0 && k<=n)return ordinary_binomials[n][k];
    int out=1;for(int j=1;j<=k;++j)out=out*(n-j+1)/j;return out;
}
template<class T> Polynomial<T> chart(Polynomial<T> p,bool reciprocal_chart) {
    if(!reciprocal_chart)return p;
    Polynomial<T> out;
    for(int j=0;j<7;++j)out[j]=j%2?-p[6-j]:p[6-j];
    return out;
}
// Power coefficients on [lo,hi] to degree-six Bernstein coefficients on [0,1].
// All chart endpoints are dyadic binary64 numbers, exact in both tiers.
template<class T> Polynomial<T> restrict(const Polynomial<T>& p,double lo,double hi) {
    Polynomial<T> power{},out{};
    const I<T> a(lo),width=I<T>(hi)-a;
    std::array<I<T>,7> ap{},wp{};ap[0]=wp[0]=I<T>(1);
    for(int j=1;j<7;++j){ap[j]=ap[j-1]*a;wp[j]=wp[j-1]*width;}
    for(int k=0;k<7;++k)for(int j=k;j<7;++j)
        power[k]=power[k]+p[j]*I<T>(choose(j,k))*ap[j-k]*wp[k];
    for(int i=0;i<7;++i)for(int k=0;k<=i;++k) {
        const T ratio=T(choose(i,k))/T(choose(6,k));
        const I<T> weight(enclosure::down(ratio),enclosure::up(ratio));
        out[i]=out[i]+power[k]*weight;
    }
    return out;
}
template<class T> std::pair<Polynomial<T>,Polynomial<T>> split(Polynomial<T> b) {
    Polynomial<T> left{},right{};left[0]=b[0];right[6]=b[6];
    for(int level=1;level<=6;++level) {
        for(int j=0;j<=6-level;++j)b[j]=(b[j]+b[j+1])*I<T>(.5);
        left[level]=b[0];right[6-level]=b[6-level];
    }
    return {left,right};
}
template<class T> int variations(const Polynomial<T>& b) {
    int previous=0,n=0;
    for(auto x:b) {
        const int sign=x.sign();if(sign==2)return -1;
        if(sign && previous && sign!=previous)++n;
        if(sign)previous=sign;
    }
    return n;
}
template<class T> I<T> power_value(const Polynomial<T>& p,int degree,I<T> x) {
    I<T> y=p[degree];for(int j=degree-1;j>=0;--j)y=y*x+p[j];return y;
}
// Horner at a single finite coordinate needs just its sign to select the
// product extrema. Preserve exact zero coefficients and the outward step
// after each operation, including when a nonzero product underflows.
template<class T> I<T> power_at_point(const I<T>* p,int degree,T x) {
    if(x==0)return p[0];
    const bool negative=x<0;
    I<T> y=p[degree];
    for(int j=degree-1;j>=0;--j) {
        if(y.zero()){y=p[j];continue;}
        const T lower=negative?y.hi:y.lo,upper=negative?y.lo:y.hi;
        y=I<T>(enclosure::down(lower*x),enclosure::up(upper*x))+p[j];
    }
    return y;
}
// Within the two compact charts, a degree-six Horner recurrence cannot
// overflow if every input is below max/16. Establish this once per solve.
template<class T> struct PowerEvaluator {
    const Polynomial<T>& p;
    int degree;
    bool bounded=false;
    PowerEvaluator(const Polynomial<T>& polynomial,int n,double lo,double hi):p(polynomial),degree(n) {
#if defined(__SSE2__)
        if constexpr(std::is_same_v<T,double>) {
            bounded=lo>=-1 && hi<=1;
            constexpr double limit=std::numeric_limits<double>::max()/16;
            for(int j=0;j<=degree;++j)
                bounded=bounded && p[j].lo>-limit && p[j].hi<limit && p[j].lo<=p[j].hi;
        }
#endif
    }
    I<T> operator()(I<T> x)const {
#if defined(__SSE2__)
        if constexpr(std::is_same_v<T,double>)if(bounded && x.lo==x.hi) {
            using namespace interval_detail;
            if(x.lo==0)return p[0];
            const auto scale=_mm_set1_pd(std::abs(x.lo));
            auto y=signed_endpoints(p[degree]);
            for(int j=degree-1;j>=0;--j) {
                if(x.lo<0)y=_mm_shuffle_pd(y,y,1);
                y=packed_up(_mm_mul_pd(y,scale));
                if(!p[j].zero())y=packed_up(_mm_add_pd(y,signed_endpoints(p[j])));
            }
            return endpoints(y);
        }
#endif
        if constexpr(std::is_same_v<T,__float128>)
            if(x.lo==x.hi && finiteq(x.lo))return power_at_point(p.data(),degree,x.lo);
        return power_value(p,degree,x);
    }
};
// Abel's identity writes p(x) on [0,1] as a convex combination of
// its coefficient prefix sums, with weights (1-x)*x^j and x^degree.
// Check both half charts, using p(-x) on the negative half. A failed
// sign test leaves the existing critical-point isolation in charge.
template<class T> bool excludes_unit_chart(const Polynomial<T>& p,int degree,double lo,double hi) {
    const int sign=p[0].sign();
    if(std::abs(sign)!=1 || lo<-1 || hi>1)return false;
    T positive=sign>0?p[0].lo:-p[0].hi,negative=positive;
    for(int j=1;j<=degree;++j) {
        const auto c=sign>0?p[j]:-p[j];
        if(!c.valid())return false;
        if(hi>0) {
            positive=enclosure::down(positive+c.lo);
            if(!(positive>0))return false;
        }
        if(lo<0) {
            negative=enclosure::down(negative+(j%2?-c.hi:c.lo));
            if(!(negative>0))return false;
        }
    }
    return true;
}
// At the bottom of derivative isolation, enclose both quadratic roots
// directly. A sign-uncertain discriminant, a chart edge, or a wide root
// enclosure is left to the monotonicity solver.
inline bool quadratic_roots(const Polynomial<double>& p,double lo,double hi,double tolerance,
        std::vector<std::pair<double,double>>& roots) {
    const auto a=p[2],b=p[1],c=p[0];
    const auto disc=physical_detail::square_value(b)-I<double>(4)*a*c;
    if(!disc.valid())return false;
    if(disc.hi<0)return true;
    if(!(disc.lo>0))return false;
    const I<double> radical(enclosure::down(std::sqrt(disc.lo)),enclosure::up(std::sqrt(disc.hi)));
    // Using q/a and c/q avoids cancellation at the smaller root.
    const auto q=I<double>(-.5)*(b+(b.lo>=0?radical:-radical));
    auto inverse=[](I<double> v){return I<double>(enclosure::down(1/v.hi),enclosure::up(1/v.lo));};
    if(!q.valid() || std::abs(q.sign())!=1 || std::abs(a.sign())!=1)return false;
    auto left=q*inverse(a),right=c*inverse(q);
    if(left.lo>right.lo)std::swap(left,right);
    if(!left.valid() || !right.valid() || left.hi>=right.lo)return false;
    for(auto x:{left,right}) {
        if(x.hi<lo || x.lo>hi)continue;
        if(x.lo<=lo || x.hi>=hi || !(x.hi>x.lo) || x.hi-x.lo>tolerance)return false;
    }
    for(auto x:{left,right})if(x.lo>lo && x.hi<hi)roots.emplace_back(x.lo,x.hi);
    return true;
}
// A complete real-root count by derivative monotonicity. Every critical
// interval is enclosed recursively and must exclude a zero of its parent.
// Ambiguous signs retain the general Bernstein fallback below.
template<class T> bool monotone_roots(const Polynomial<T>& p,int degree,double lo,double hi,
        double tolerance,std::vector<std::pair<double,double>>& roots,int& work,int budget,bool use_proposals=false) {
    if(++work>budget)return false;
    while(degree>0 && p[degree].zero())--degree;
    if(!p[degree].valid() || p[degree].sign()==2)return false;
    if(degree==0)return p[0].sign()==1 || p[0].sign()==-1;
    if(degree>=3 && excludes_unit_chart(p,degree,lo,hi))return true;
    if constexpr(std::is_same_v<T,double>)
        if(degree==2 && quadratic_roots(p,lo,hi,tolerance,roots))return true;
    Polynomial<T> derivative{};
    for(int j=1;j<=degree;++j)derivative[j-1]=I<T>(j)*p[j];
    std::vector<std::pair<double,double>> critical;
    if(degree>1 && !monotone_roots(derivative,degree-1,lo,hi,
            std::max(tolerance,1e-9),critical,work,budget,use_proposals))return false;
    const PowerEvaluator<T> evaluate(p,degree,lo,hi);
    // A simple crossing in a monotone segment is already unique. Find a
    // candidate with scalar Newton steps and verify its two endpoint signs.
    // Any failed proposal leaves the original interval Newton solve intact.
    std::array<double,7> center{};
    if(use_proposals)for(int j=0;j<=degree;++j)center[j]=double(p[j].lo*.5+p[j].hi*.5);
    auto propose=[&](double& a,double& b,int orientation) {
        double x=a+(b-a)*.5,l=a,h=b;
        for(int iteration=0;iteration<16;++iteration) {
            double f=center[degree],slope=0;
            for(int j=degree-1;j>=0;--j){slope=slope*x+f;f=f*x+center[j];}
            if(!std::isfinite(f) || slope==0)return false;
            const double step=f/slope;
            if(std::abs(step)<.125*tolerance) {
                const double lo=std::max(a,x-.375*tolerance),hi=std::min(b,x+.375*tolerance);
                if(hi>lo && hi-lo<=tolerance && evaluate(I<T>(lo)).sign()==orientation &&
                   evaluate(I<T>(hi)).sign()==-orientation){a=lo;b=hi;return true;}
                return false;
            }
            if((f>0)==(orientation>0))l=x;else h=x;
            const double next=x-step;
            x=next>l && next<h?next:l+(h-l)*.5;
        }
        return false;
    };
    double left=lo;
    int sl=evaluate(I<T>(left)).sign();
    if(sl!=1 && sl!=-1)return false;
    for(std::size_t k=0;k<=critical.size();++k) {
        const bool has_band=k<critical.size();
        const double right=has_band?critical[k].first:hi;
        // A strict interval sign is valid at both ends of the critical band.
        // Carry it across the band to the following monotone segment.
        const I<T> band(T(right),T(has_band?critical[k].second:right));
        const int sr=evaluate(band).sign();
        if(sr!=1 && sr!=-1)return false;
        if(sl!=sr) {
            double a=left,b=right;
            if(use_proposals && b-a>tolerance) {
                if(++work>budget)return false;
                propose(a,b,sl);
            }
            for(int iteration=0;iteration<64 && b-a>tolerance;++iteration) {
                if(++work>budget)return false;
                const double m=a+(b-a)*.5;
                const auto fm=evaluate(I<T>(m));
                const auto d=power_value(derivative,degree-1,I<T>(T(a),T(b)));
                bool contracted=false;
                if(d.valid() && (d.lo>0 || d.hi<0)) {
                    const I<T> inv(enclosure::down(T(1)/d.hi),enclosure::up(T(1)/d.lo));
                    const auto n=I<T>(m)-fm*inv;
                    double l=double(n.lo),h=double(n.hi);
                    if(T(l)>n.lo)l=std::nextafter(l,-INFINITY);
                    if(T(h)<n.hi)h=std::nextafter(h,INFINITY);
                    l=std::max(a,l);h=std::min(b,h);
                    if(h>l && h-l<.75*(b-a)){a=l;b=h;contracted=true;}
                }
                if(!contracted) {
                    const int sm=fm.sign();
                    if(sm!=1 && sm!=-1)return false;
                    // Contraction preserves the unique root in [a,b]. Its
                    // orientation is fixed throughout this monotone segment,
                    // including when the root coincides with a new endpoint.
                    if(sl==sm)a=m;else b=m;
                }
            }
            if(!(b>a) || b-a>tolerance)return false;
            roots.emplace_back(a,b);
        }
        if(has_band){left=critical[k].second;sl=sr;}
    }
    return true;
}
template<class T=double> inline bool contract_physical(double radius,const Geometry& p,bool chart,double& lo,double& hi,
                               double tolerance) {
    if(2*(hi-lo)<=tolerance)return true;
    const physical_detail::Ray<I<T>> ray(I<T>(radius),p);
    for(int iteration=0;iteration<16;++iteration) {
        if(2*(hi-lo)<=tolerance)return true;
        const double mid=lo+(hi-lo)*.5;
        const auto f=ray.value(I<T>(mid),chart);
        const auto range=ray.angular(I<T>(lo,hi),chart);
        if(!f || !range || !range->t.valid() || !(range->t.lo>0 || range->t.hi<0))return false;
        const auto inv=I<T>(enclosure::down(1/range->t.hi),enclosure::up(1/range->t.lo));
        const auto candidate=I<T>(mid)-(*f)*inv;
        double lower=double(candidate.lo),upper=double(candidate.hi);
        if(T(lower)>candidate.lo)lower=std::nextafter(lower,-INFINITY);
        if(T(upper)<candidate.hi)upper=std::nextafter(upper,INFINITY);
        const double l=std::max(lo,lower),h=std::min(hi,upper);
        if(!(h>l) || !(h-l<.8*(hi-lo)))return false;
        lo=l;hi=h;
    }
    return 2*(hi-lo)<=tolerance;
}
// Contract an already certified simple-root interval. This changes neither
// the root count nor the enclosing arithmetic; unsuccessful contraction
// leaves the incumbent Bernstein subdivision available as a fallback.
template<class T> bool contract_root(const Polynomial<T>& power,double& lo,double& hi,
                                     double angular_tolerance) {
    for(int iteration=0;iteration<12;++iteration) {
        if(2*(hi-lo)<=angular_tolerance)return true;
        const double mid=lo+(hi-lo)*.5;
        I<T> f=power[6],d=I<T>(6)*power[6],range{T(lo),T(hi)};
        for(int j=5;j>=0;--j)f=f*I<T>(mid)+power[j];
        for(int j=5;j>=1;--j)d=d*range+I<T>(j)*power[j];
        if(!d.valid() || !(d.lo>0 || d.hi<0))return false;
        const I<T> inverse(enclosure::down(T(1)/d.hi),enclosure::up(T(1)/d.lo));
        const I<T> candidate=I<T>(mid)-f*inverse;
        // Convert an enclosure outward when T is wider than binary64.
        double l=double(candidate.lo),h=double(candidate.hi);
        if(T(l)>candidate.lo)l=std::nextafter(l,-INFINITY);
        if(T(h)<candidate.hi)h=std::nextafter(h,INFINITY);
        l=std::max(lo,l);h=std::min(hi,h);
        if(!(h>l) || !(h-l<.8*(hi-lo)))return false;
        lo=l;hi=h;
    }
    return 2*(hi-lo)<=angular_tolerance;
}
}
// One immutable epoch: promoted coefficients are constructed once and reused
// at every radial node, including new nodes appended by later refinement.
struct AngularCoefficientCache {
    std::shared_ptr<point_polynomial_detail::LensContext> lens_context;
    std::shared_ptr<const point_polynomial_detail::Cache<double>> point_signs;
    std::shared_ptr<const point_polynomial_detail::Cache<long double>> wide_point_signs;
    std::size_t point_sign_requests=0,point_sign_threshold=64;
    Geometry geometry;
    std::array<double,8> identity;
    std::optional<std::array<surface_detail::RadialPolynomialT<__float128>,7>> quad;
    explicit AngularCoefficientCache(const Geometry& p):geometry(p),
        identity{p.X,p.Y,p.rho,p.m1,p.m2,p.a,p.bx,p.by}{}
    angular_detail::Polynomial<__float128> at_quad(double radius) {
        using IQ=angular_detail::I<__float128>;
        if(!quad) {
            surface_detail::RadialPolynomialT<__float128> R;R.degree=1;R.c[1]=IQ(1);
            quad=boundary_from_radius(R,geometry).coefficients;
        }
        angular_detail::Polynomial<__float128> out;
        for(int k=0;k<7;++k) {
            const auto& c=(*quad)[k];out[k]=angular_detail::power_at_point(c.c.data(),c.degree,__float128(radius));
        }
        return out;
    }
};
struct AngularBracket {double lo=0,hi=0;};
struct AngularArc {double lo=0,hi=0;};
struct ImageExclusion {Complex center;double radius=0;};
struct AngularOptions {
    double endpoint_tolerance=1e-12;
    int maximum_boxes=8192;
    bool allow_quad=true;
    bool fast_roots=true;
    const std::vector<ImageExclusion>* exclusions=nullptr;
    const ImageExclusion* inclusion=nullptr;
    bool uniform_shortcuts=false;
};
struct AngularTopology {
    boost::container::small_vector<AngularBracket,6> roots;
    boost::container::small_vector<AngularArc,3> arcs;
    bool completed=false;
    const char* reason="not_started";
    int double_boxes=0,quad_boxes=0,quad_promotions=0;
    // Root brackets bound the geometric angular-measure uncertainty.
    double angular_measure_error=0;
};

// -1 outside, +1 inside, 0 unresolved. An excluded ball is certified to
// contain whole image components and its flux is bounded separately.
inline int angular_membership(double R,double theta,const Geometry& p,const AngularOptions& options) {
    const Complex z=std::polar(R,theta);
    const double guard=64*std::numeric_limits<double>::epsilon()*(1+R);
    bool uncertain=false;
    if(options.inclusion) {
        const double distance=std::abs(z-options.inclusion->center);
        if(distance-guard>options.inclusion->radius)return -1;
        uncertain=distance+guard>=options.inclusion->radius;
    }
    if(options.exclusions)for(auto ball:*options.exclusions) {
        const double distance=std::abs(z-ball.center);
        if(distance+guard<ball.radius)return -1;
        uncertain=uncertain || distance-guard<=ball.radius;
    }
    double phi;
    try {phi=evaluate(R,theta,p).phi;}
    catch(const std::domain_error&){return -1;}
    if(!std::isfinite(phi) || phi==0 || (phi>0 && uncertain))return 0;
    return phi>0?1:-1;
}
inline AngularTopology finish_topology(AngularTopology out,double R,const Geometry& p,AngularOptions options={}) {
    const double pi=std::acos(-1.);
    std::sort(out.roots.begin(),out.roots.end(),[](auto x,auto y){return x.lo<y.lo;});
    if(out.roots.size()>6){out.reason="root_count_invalid";return out;}
    auto repair_bracket=[&](AngularBracket& root) {
        const double centre=(root.lo+root.hi)*.5;
        const bool chart=std::abs(std::tan(centre*.5))>1;
        double shift=chart?pi:0;
        while(centre-shift>pi)shift+=2*pi;
        while(centre-shift<-pi)shift-=2*pi;
        const double pad=32*std::numeric_limits<double>::epsilon();
        double lo=std::nextafter(std::tan((root.lo-shift)*.5)-pad,-INFINITY);
        double hi=std::nextafter(std::tan((root.hi-shift)*.5)+pad,INFINITY);
        bool ok=angular_detail::contract_physical(R,p,chart,lo,hi,1e-12);
        if(!ok && options.allow_quad) {
            if constexpr(std::numeric_limits<long double>::digits==64)
                ok=angular_detail::contract_physical<long double>(R,p,chart,lo,hi,1e-12);
            if(!ok) {
                ++out.quad_promotions;
                ok=angular_detail::contract_physical<__float128>(R,p,chart,lo,hi,1e-12);
                ++out.quad_boxes;
            }
        }
        if(!ok)return false;
        root.lo=std::max(root.lo,std::nextafter(shift+2*std::atan(lo),-INFINITY));
        root.hi=std::min(root.hi,std::nextafter(shift+2*std::atan(hi),INFINITY));
        return root.hi>root.lo;
    };
    // Once two proposals have identical brackets, deterministic contraction
    // of either one gives the same interval. Let the caller re-isolate roots.
    const auto identical=[](AngularBracket a,AngularBracket b) {
        return a.lo==b.lo && a.hi==b.hi;
    };
    auto precise_bracket=[&](AngularBracket& root,double goal) {
        using Q=__float128;using IQ=angular_detail::I<Q>;
        const double centre=(root.lo+root.hi)*.5;
        const bool chart=std::abs(std::tan(centre*.5))>1;
        const Q qpi=acosq(Q(-1));Q shift=chart?qpi:Q(0);
        while(Q(centre)-shift>qpi)shift+=2*qpi;
        while(Q(centre)-shift<-qpi)shift-=2*qpi;
        const Q a=tanq((Q(root.lo)-shift)/2),b=tanq((Q(root.hi)-shift)/2);
        if(!(b>a))return false;
        double lo=double(a),hi=double(b);
        if(Q(lo)>a)lo=std::nextafter(lo,-INFINITY);
        if(Q(hi)<b)hi=std::nextafter(hi,INFINITY);
        ++out.quad_promotions;
        const physical_detail::Ray<IQ> ray(IQ(R),p);
        const auto sign=[&](double t){const auto q=ray.value(IQ(t),chart);return q?q->sign():2;};
        int sl=sign(lo),sh=sign(hi);if((sl!=1&&sl!=-1)||(sh!=1&&sh!=-1)||sl==sh)return false;
        for(int iteration=0;iteration<80 && 2*(hi-lo)>goal;++iteration){
            if(angular_detail::contract_physical<Q>(R,p,chart,lo,hi,goal))break;
            const double mid=lo+(hi-lo)*.5;if(!(mid>lo&&mid<hi))break;
            const int sm=sign(mid);if(sm!=1&&sm!=-1)return false;
            if(sm==sl)lo=mid;else hi=mid;
        }
        ++out.quad_boxes;
        const Q lower=shift+2*atanq(Q(lo)),upper=shift+2*atanq(Q(hi));
        double l=double(lower),h=double(upper);
        if(Q(l)>lower)l=std::nextafter(l,-INFINITY);
        if(Q(h)<upper)h=std::nextafter(h,INFINITY);
        root.lo=std::max(root.lo,l);root.hi=std::min(root.hi,h);
        return root.hi>root.lo;
    };
    if(options.inclusion || (options.exclusions && !options.exclusions->empty())) {
        std::vector<AngularBracket> retained;
        for(auto root:out.roots) {
            const double centre=(root.lo+root.hi)*.5;
            const Complex z=std::polar(R,centre);
            const double uncertainty=R*(root.hi-root.lo)*.5+
                64*std::numeric_limits<double>::epsilon()*(1+R);
            bool excluded=false,uncertain=false;
            if(options.inclusion) {
                const double distance=std::abs(z-options.inclusion->center);
                if(distance-uncertainty>options.inclusion->radius)excluded=true;
                else uncertain=distance+uncertainty>=options.inclusion->radius;
            }
            if(options.exclusions)for(auto ball:*options.exclusions) {
                const double distance=std::abs(z-ball.center);
                if(distance+uncertainty<ball.radius){excluded=true;break;}
                uncertain=uncertain || distance-uncertainty<=ball.radius;
            }
            if(excluded)continue;
            if(uncertain){out.reason="exclusion_root_ambiguous";return out;}
            retained.push_back(root);
        }
        out.roots.assign(std::make_move_iterator(retained.begin()),std::make_move_iterator(retained.end()));
    }
    for(std::size_t i=1;i<out.roots.size();++i)if(out.roots[i-1].hi>=out.roots[i].lo) {
        // Coarse flux-budget brackets can touch even though isolation proved
        // distinct roots. Tighten only this pair, preserving other roots and
        // their completeness certificate.
        if(identical(out.roots[i-1],out.roots[i])) {out.reason="overlapping_root_brackets";return out;}
        if(options.endpoint_tolerance>1e-12) {
            repair_bracket(out.roots[i-1]);repair_bracket(out.roots[i]);
        }
        if(options.allow_quad)for(int attempt=0;attempt<8 && out.roots[i-1].hi>=out.roots[i].lo;++attempt){
            const auto& a=out.roots[i-1];const auto& b=out.roots[i];
            if(identical(a,b))break;
            double goal=std::min(1e-12,.125*std::max(std::abs((b.lo+b.hi-a.lo-a.hi)*.5),std::min(a.hi-a.lo,b.hi-b.lo)));
            goal=std::max(1e-30,std::ldexp(goal,-4*attempt));
            if(!precise_bracket(out.roots[i-1],goal)||!precise_bracket(out.roots[i],goal))break;
        }
        if(out.roots[i-1].hi>=out.roots[i].lo) {
            out.reason="overlapping_root_brackets";return out;
        }
    }
    if(out.roots.size()%2){out.reason="root_count_invalid";return out;}
    // Every accepted bracket contains one simple crossing. Membership
    // alternates, so one witness in the largest circular gap determines all
    // arcs. Avoid repeatedly evaluating tiny, cancellation-prone fold gaps.
    double witness=.123;std::size_t witness_gap=0;
    if(!out.roots.empty()) {
        double widest=out.roots.front().lo+2*pi-out.roots.back().hi;
        witness=out.roots.back().hi+widest*.5;
        for(std::size_t i=1;i<out.roots.size();++i) {
            const double width=out.roots[i].lo-out.roots[i-1].hi;
            if(width>widest){widest=width;witness=out.roots[i-1].hi+width*.5;witness_gap=i;}
        }
    }
    const int witness_sign=angular_membership(R,witness,p,options);
    if(!witness_sign){out.reason="ambiguous_arc_witness";return out;}
    const bool initial_inside=(witness_sign>0)!=(witness_gap%2!=0);
    double left=-pi*.5;
    for(std::size_t i=0;i<=out.roots.size();++i) {
        const double right=i<out.roots.size()?out.roots[i].lo:pi*1.5;
        if(!(right>left)){out.reason="chart_endpoint_root";return out;}
        if(initial_inside!=(i%2!=0)) {
            const double start=i? .5*(out.roots[i-1].lo+out.roots[i-1].hi):-pi*.5;
            const double stop=i<out.roots.size()? .5*(out.roots[i].lo+out.roots[i].hi):pi*1.5;
            out.arcs.push_back({start,stop});
        }
        if(i<out.roots.size()) {
            out.angular_measure_error+=out.roots[i].hi-out.roots[i].lo;
            left=out.roots[i].hi;
        }
    }
    // Join an arc crossing the fixed chart seam. Its two physical endpoints
    // then share one immutable angular map and one endpoint-weighted rule.
    if(out.arcs.size()>1 && out.arcs.front().lo==-pi*.5 && out.arcs.back().hi==pi*1.5) {
        AngularArc joined{out.arcs.back().lo,out.arcs.front().hi+2*pi};
        out.arcs.erase(out.arcs.begin());out.arcs.back()=joined;
    }
    out.completed=true;out.reason="completed";return out;
}
// Promote only one unresolved continued root. Previously proved siblings and
// the band's crossing count remain valid; no new global sextic isolation is
// needed merely because this root's binary64 residual is cancellation-limited.
template<class Q> inline std::optional<AngularBracket> continued_root_precise(double R,double coordinate,bool chart,
        const Geometry& p,const AngularOptions& options) {
    using namespace angular_detail;using IQ=I<Q>;
    const physical_detail::Ray<Q> scalar_ray(Q(R),p);
    const physical_detail::Ray<IQ> proof_ray(IQ(R),p);
    Q t=coordinate;
    for(int iteration=0;iteration<12;++iteration) {
        const auto f=scalar_ray.angular(t,chart);
        if(!f || f->t==0 || !finiteq(f->v) || !finiteq(f->t))return std::nullopt;
        const Q step=f->v/f->t;
        if(!finiteq(step) || fabsq(step)>Q(.1))return std::nullopt;
        t-=step;
        if constexpr(std::is_same_v<Q,long double>) {
            if(std::abs(step)<4*std::numeric_limits<Q>::epsilon()*(1+std::abs(t)))break;
        } else if(fabsq(step)<Q(1e-30)*(1+fabsq(t)))break;
    }
    auto angle_bracket=[&](IQ k)->std::optional<AngularBracket> {
        auto lower=[](Q x){double d=double(x);return Q(d)>x?std::nextafter(d,-INFINITY):d;};
        auto upper=[](Q x){double d=double(x);return Q(d)<x?std::nextafter(d,INFINITY):d;};
        const double pi=std::acos(-1.);
        double lo=(chart?pi:0)+2*std::atan(lower(k.lo));
        double hi=(chart?pi:0)+2*std::atan(upper(k.hi));
        while((lo+hi)*.5<-pi*.5){lo+=2*pi;hi+=2*pi;}
        while((lo+hi)*.5>pi*1.5){lo-=2*pi;hi-=2*pi;}
        lo=std::nextafter(lo,-INFINITY);hi=std::nextafter(hi,INFINITY);
        if(hi-lo<=options.endpoint_tolerance)return AngularBracket{lo,hi};
        return std::nullopt;
    };
    const Q sign_width=Q(options.endpoint_tolerance)*Q(.15);
    const IQ bracket(enclosure::down(t-sign_width),enclosure::up(t+sign_width));
    const auto left=proof_ray.value(IQ(bracket.lo,bracket.lo),chart);
    const auto right=proof_ray.value(IQ(bracket.hi,bracket.hi),chart);
    if(left && right && left->sign()*right->sign()==-1) {
        auto result=angle_bracket(bracket);
        if(result)return result;
    }
    if constexpr(std::is_same_v<Q,long double>)return std::nullopt;
    const auto point=proof_ray.angular(IQ(t,t),chart);
    const auto f=scalar_ray.angular(t,chart);
    if(!point || !f || f->t==0)return std::nullopt;
    const IQ A(Q(1)/f->t,Q(1)/f->t);
    Q width=Q(options.endpoint_tolerance)*Q(.1);
    for(int attempt=0;attempt<8;++attempt) {
        const IQ domain(enclosure::down(t-width),enclosure::up(t+width));
        const auto range=proof_ray.angular(domain,chart);
        if(range) {
            const auto residual=IQ(1)-A*range->t;
            const auto k=IQ(t,t)-A*point->v+residual*(domain-IQ(t,t));
            if(k.valid() && std::max(fabsq(residual.lo),fabsq(residual.hi))<Q(.5) &&
               k.lo>domain.lo && k.hi<domain.hi && 2*(k.hi-k.lo)<Q(options.endpoint_tolerance)*Q(.9)) {
                return angle_bracket(k);
            }
        }
        width*=4;
    }
    return std::nullopt;
}
// A point evaluation, separate from the interval proof for a whole box.
// Bound forward error in the factored lens map before squaring its residual.
// This avoids expanded-polynomial cancellation at a faint companion pole.
class AngularPointSign {
    using T=long double;
    static constexpr T eps=std::numeric_limits<T>::epsilon();
    const Geometry& p_;
    T r_,primary_,base_error_;
public:
    AngularPointSign(double R,const Geometry& p):p_(p),r_(R) {
        primary_=r_-(T(1)-T(p.m1)-T(p.m2))/r_;
        base_error_=64*eps*(1+r_+(1+std::abs(T(p.m1))+std::abs(T(p.m2)))/r_+
            std::abs(T(p.X))+std::abs(T(p.Y)));
    }
    int operator()(double coordinate,bool chart)const {
        if constexpr(std::numeric_limits<T>::digits!=64 || std::numeric_limits<T>::max_exponent<8192)return 0;
        if(!(std::abs(coordinate)<=5))return 0;
        const T t=coordinate,square=t*t,factor=(chart?T(-1):T(1))/(1+square);
        const T u=(1-square)*factor,v=2*t*factor;
        T gx=primary_*u-p_.X,gy=primary_*v-p_.Y,err=base_error_;
        for(int j=0;j<2;++j) {
            const T x=j?p_.bx:p_.a,y=j?p_.by:0,m=j?p_.m2:p_.m1;
            const T dx=r_*u-x,dy=r_*v-y,lower=std::max(std::abs(dx),std::abs(dy));
            // Position, chart and subtraction errors in Euclidean norm.
            const T shift=32*eps*(1+r_+std::abs(x)+std::abs(y));
            if(!(lower>2*shift))return 0;
            const T scale=m/(dx*dx+dy*dy);
            gx-=dx*scale;gy-=dy*scale;
            // The exact inversion map changes by |delta|/(|z| |z+delta|).
            // Include rounded reciprocal, scaling and both accumulated sums.
            err+=std::abs(m)/lower*(2*shift/lower+32*eps)+
                16*eps*(std::abs(gx)+std::abs(gy));
        }
        const T norm=gx*gx+gy*gy,rho2=T(p_.rho)*p_.rho,delta=rho2-norm;
        err*=2;
        const T bound=2*err*(std::abs(gx)+std::abs(gy)+err)+16*eps*(rho2+norm);
        return delta>bound?1:delta<-bound?-1:0;
    }
};
// An event-free radial band certifies the total crossing count. Continue
// those roots locally, prove disjoint root enclosures, and account for every
// crossing; the global sextic solver remains the fallback for an unresolved
// radius. No parameter-derivative path is executed here.
inline AngularTopology continued_topology(double R,const Geometry& p,const AngularTopology& inherited,
                                         AngularOptions options={},int certified_count=-1,AngularCoefficientCache* cache=nullptr) {
    using namespace angular_detail;
    AngularTopology out;
    if((certified_count<0 && !inherited.completed) || !enclosure::environment_ok()){out.reason="continuation_unavailable";return out;}
    if(certified_count>=0 && (certified_count>6 || certified_count%2 || inherited.roots.size()!=std::size_t(certified_count))) {
        out.reason="continuation_count_witness";return out;
    }
    if(inherited.roots.empty()) {
        bool inside=!inherited.arcs.empty();
        if(certified_count==0) {
            const int sign=angular_membership(R,.123,p,options);
            if(!sign){out.reason="continuation_zero_witness";return out;}
            inside=sign>0;
        }
        if(inside)out.arcs={{-std::acos(-1.)*.5,std::acos(-1.)*1.5}};
        out.completed=true;out.reason="continued_zero_count";return out;
    }
    const double pi=std::acos(-1.),eps=std::numeric_limits<double>::epsilon();
    const physical_detail::Ray<double> ray(R,p);
    const physical_detail::Ray<I<double>> proof_ray(I<double>(R),p);
    std::optional<AngularPointSign> physical_sign;
    if(options.uniform_shortcuts && options.allow_quad)physical_sign.emplace(R,p);
    std::optional<point_polynomial_detail::Cache<double>::Radius> point_polynomial;
    std::optional<point_polynomial_detail::Cache<long double>::Radius> wide_point_polynomial;
    if(cache)++cache->point_sign_requests;
    bool tried_polynomial=false;
    auto prepare_polynomial=[&]() {
        tried_polynomial=true;
        if(cache && cache->identity==std::array<double,8>{p.X,p.Y,p.rho,p.m1,p.m2,p.a,p.bx,p.by} &&
           cache->point_sign_requests>=cache->point_sign_threshold) {
            // Polynomial signs imply physical signs only away from lens poles.
            // Verify absence of poles on this whole radius circle once.
            const auto r2=I<double>(R)*I<double>(R);
            if(std::abs((r2-I<double>(p.a)*I<double>(p.a)).sign())==1 &&
               std::abs((r2-I<double>(p.bx)*I<double>(p.bx)-I<double>(p.by)*I<double>(p.by)).sign())==1) {
                if(options.endpoint_tolerance>=1e-10) {
                    if(!cache->point_signs)cache->point_signs=std::make_shared<const point_polynomial_detail::Cache<double>>(cache->lens_context?cache->lens_context->table<double>(p):point_polynomial_detail::Cache<double>(p));
                    point_polynomial=cache->point_signs->at(R);
                } else if(!options.uniform_shortcuts && std::numeric_limits<long double>::digits==64) {
                    if(!cache->wide_point_signs)cache->wide_point_signs=std::make_shared<const point_polynomial_detail::Cache<long double>>(cache->lens_context?cache->lens_context->table<long double>(p):point_polynomial_detail::Cache<long double>(p));
                    wide_point_polynomial=cache->wide_point_signs->at(R);
                }
            }
        }
    };
    for(auto root:inherited.roots) {
        const double angle=root.lo+(root.hi-root.lo)*.5;
        double coordinate=std::tan(angle*.5);bool chart=std::abs(coordinate)>1;
        if(chart)coordinate=-1/coordinate;
        bool solved=false;
        // The accepted line-search evaluation is the next Newton centre.
        // Retain it instead of evaluating the same point twice.
        auto f=ray.angular(coordinate,chart);
        for(int iteration=0;iteration<24;++iteration) {
            if(!f || f->t==0 || !std::isfinite(f->v) || !std::isfinite(f->t))break;
            double step=f->v/f->t;
            if(!std::isfinite(step))break;
            // Keep the accepted centre when its next correction is already
            // below the endpoint budget. The interval proof below decides
            // acceptance; another rounded Newton evaluation adds no witness.
            if(std::abs(step)<std::max(16*eps*(1+std::abs(coordinate)),options.endpoint_tolerance*.02))break;
            if(std::abs(step)>1)step=std::copysign(1.,step);
            double candidate=coordinate-step;
            bool accepted=false;
            std::optional<physical_detail::AngularEvaluation<double>> next;
            for(int retry=0;retry<12;++retry) {
                if(std::abs(candidate)<4) {
                    next=ray.angular(candidate,chart);
                    if(next && (std::abs(next->v)<std::abs(f->v) ||
                       std::abs(step)<16*eps*(1+std::abs(coordinate)))){accepted=true;break;}
                }
                step*=.5;candidate=coordinate-step;
            }
            if(!accepted)break;
            coordinate=candidate;f=next;
            if(std::abs(step)<std::max(16*eps*(1+std::abs(coordinate)),options.endpoint_tolerance*.02)){solved=true;break;}
        }
        // A represented centre need not meet a scalar residual threshold:
        // acceptance depends only on the following interval inclusion proof.
        (void)solved;
        // The band already certifies the total number of roots. Disjoint
        // sign-changing brackets give that many existing roots, hence also
        // uniqueness/completeness, without a Jacobian enclosure per root.
        const double sign_width=std::max(options.endpoint_tolerance*.2,64*eps*(1+std::abs(coordinate)));
        const double left=std::nextafter(coordinate-sign_width,-INFINITY),right=std::nextafter(coordinate+sign_width,INFINITY);
        auto sign_at=[&](double t) {
            if(physical_sign) {
                const int sign=(*physical_sign)(t,chart);
                if(sign)return sign;
            }
            if(!tried_polynomial)prepare_polynomial();
            if(point_polynomial){const int sign=point_polynomial->sign(t,chart);if(sign)return sign;}
            if(wide_point_polynomial){const int sign=wide_point_polynomial->sign(t,chart);if(sign)return sign;}
            const auto value=proof_ray.value(I<double>(t),chart);
            return value?value->sign():0;
        };
        const int left_sign=sign_at(left),right_sign=sign_at(right);
        if(left_sign*right_sign==-1 && 2*(right-left)<=options.endpoint_tolerance) {
            double lo=(chart?pi:0)+2*std::atan(left),hi=(chart?pi:0)+2*std::atan(right);
            while((lo+hi)*.5<-pi*.5){lo+=2*pi;hi+=2*pi;}
            while((lo+hi)*.5>pi*1.5){lo-=2*pi;hi-=2*pi;}
            out.roots.push_back({std::nextafter(lo,-INFINITY),std::nextafter(hi,INFINITY)});
            ++out.double_boxes;continue;
        }
        auto centre=proof_ray.angular(I<double>(coordinate),chart);
        const auto& estimate=f;
        if(!centre || !estimate || estimate->t==0 || !std::isfinite(estimate->t)) {
            out.reason="continuation_centre";return out;
        }
        const I<double> A(1/estimate->t);
        double width=std::max(options.endpoint_tolerance*.25,64*eps*(1+std::abs(coordinate)));
        bool proven=false;
        const bool residual_limited=std::abs(A.lo)*(centre->v.hi-centre->v.lo)>options.endpoint_tolerance*.5;
        for(int attempt=0;attempt<(residual_limited?0:12);++attempt) {
            ++out.double_boxes;
            const I<double> domain(std::nextafter(coordinate-width,-INFINITY),std::nextafter(coordinate+width,INFINITY));
            auto range=proof_ray.angular(domain,chart);
            if(range) {
                const auto residual=I<double>(1)-A*range->t;
                const auto k=I<double>(coordinate)-A*centre->v+residual*(domain-I<double>(coordinate));
                if(k.valid() && std::max(std::abs(residual.lo),std::abs(residual.hi))<.5 &&
                   k.lo>domain.lo && k.hi<domain.hi && 2*(k.hi-k.lo)<=options.endpoint_tolerance) {
                    double lo=(chart?pi:0)+2*std::atan(k.lo),hi=(chart?pi:0)+2*std::atan(k.hi);
                    while((lo+hi)*.5<-pi*.5){lo+=2*pi;hi+=2*pi;}
                    while((lo+hi)*.5>pi*1.5){lo-=2*pi;hi-=2*pi;}
                    out.roots.push_back({std::nextafter(lo,-INFINITY),std::nextafter(hi,INFINITY)});
                    proven=true;break;
                }
            }
            width*=4;
        }
        if(!proven && options.allow_quad) {
            std::optional<AngularBracket> bracket;
            if constexpr(std::numeric_limits<long double>::digits==64)
                bracket=continued_root_precise<long double>(R,coordinate,chart,p,options);
            if(!bracket) {
                ++out.quad_promotions;
                bracket=continued_root_precise<__float128>(R,coordinate,chart,p,options);
                if(bracket)++out.quad_boxes;
            }
            if(bracket){out.roots.push_back(*bracket);proven=true;}
        }
        if(!proven){out.reason="continuation_inclusion";return out;}
    }
    if(out.roots.size()!=inherited.roots.size()){out.reason="continuation_count";return out;}
    auto finished=finish_topology(std::move(out),R,p,options);
    if(finished.completed && finished.roots.size()!=inherited.roots.size()) {
        finished.completed=false;finished.reason="continuation_count";
    }
    return finished;
}
inline AngularTopology angular_topology(double R,const Geometry& p,
                                        AngularOptions options={},AngularCoefficientCache* cache=nullptr) {
    using namespace angular_detail;
    AngularTopology out;
    p.validate();
    if(cache && cache->identity!=std::array<double,8>{p.X,p.Y,p.rho,p.m1,p.m2,p.a,p.bx,p.by}) {
        out.reason="coefficient_cache_identity";return out;
    }
    if(!(R>0) || !std::isfinite(R) || !(options.endpoint_tolerance>0) ||
       !std::isfinite(options.endpoint_tolerance) || options.maximum_boxes<1) {
        out.reason="invalid_config";return out;
    }
    if(!enclosure::environment_ok()) {out.reason="floating_environment";return out;}
    const auto coefficients=boundary_as<I<double>>(R,p).coefficients;
    std::optional<Polynomial<__float128>> quad_coefficients;
    const double pi=std::acos(-1.0);
    bool failed=false;
    auto angle=[&](double t,bool reciprocal_chart) {
        return (reciprocal_chart?pi:0)+2*std::atan(t);
    };
    auto accept=[&](double lo,double hi,bool reciprocal_chart) {
        // libm conversion is not an interval operation. Expand the reported
        // angular bracket; polynomial sign decisions remain in the charts.
        out.roots.push_back({std::nextafter(angle(lo,reciprocal_chart),-INFINITY),
                             std::nextafter(angle(hi,reciprocal_chart),INFINITY)});
    };
    // Refine only a promoted box. Previously excluded boxes and accepted roots
    // survive escalation; quad coefficients are lazily reconstructed once.
    auto isolate_quad=[&](double lo,double hi,bool reciprocal_chart) {
        if(!options.allow_quad){out.reason="precision_required";failed=true;return;}
        ++out.quad_promotions;
        if(!quad_coefficients)
            quad_coefficients=options.fast_roots && cache?cache->at_quad(R):boundary_as<I<__float128>>(R,p).coefficients;
        std::vector<std::pair<double,double>> contracted_roots;int contracted_work=0;
        if(options.fast_roots && monotone_roots(chart(*quad_coefficients,reciprocal_chart),6,lo,hi,
                std::max(options.endpoint_tolerance*.5,1e-7),contracted_roots,contracted_work,
                options.maximum_boxes-out.double_boxes-out.quad_boxes,options.uniform_shortcuts)) {
            out.quad_boxes+=contracted_work;
            bool complete=true;
            for(auto& root:contracted_roots) {
                if(!contract_physical(R,p,reciprocal_chart,root.first,root.second,options.endpoint_tolerance) &&
                   !contract_root(chart(*quad_coefficients,reciprocal_chart),root.first,root.second,options.endpoint_tolerance)) {
                    complete=false;
                    break;
                }
            }
            if(complete) {
                for(auto root:contracted_roots)accept(root.first,root.second,reciprocal_chart);
                return;
            }
        }
        struct Box {double lo,hi;Polynomial<__float128> b;};
        std::vector<Box> pending{{lo,hi,restrict(chart(*quad_coefficients,reciprocal_chart),lo,hi)}};
        while(!pending.empty() && !failed) {
            auto box=pending.back();pending.pop_back();++out.quad_boxes;
            if(out.double_boxes+out.quad_boxes>options.maximum_boxes) {
                out.reason="box_budget";failed=true;break;
            }
            const int n=variations(box.b);
            // A zero endpoint may be an exact shared root. Do not silently drop
            // it or count it twice. The event layer must resolve that case.
            if(box.b[0].sign()==0 || box.b[6].sign()==0) {
                out.reason="multiple_or_chart_endpoint_root";failed=true;break;
            }
            if(n==0)continue;
            if(options.fast_roots && n==1 && box.b[0].sign()*box.b[6].sign()==-1) {
                double l=box.lo,h=box.hi;
                if(contract_physical(R,p,reciprocal_chart,l,h,options.endpoint_tolerance) ||
                   contract_root(chart(*quad_coefficients,reciprocal_chart),l,h,options.endpoint_tolerance)) {
                    accept(l,h,reciprocal_chart);continue;
                }
            }
            if(n==1 && box.b[0].sign()*box.b[6].sign()==-1 &&
               angle(box.hi,reciprocal_chart)-angle(box.lo,reciprocal_chart)<=options.endpoint_tolerance) {
                accept(box.lo,box.hi,reciprocal_chart);continue;
            }
            const double mid=box.lo+(box.hi-box.lo)*.5;
            if(!(mid>box.lo && mid<box.hi)) {
                out.reason="unresolved_root_cluster";failed=true;break;
            }
            auto halves=split(box.b);
            pending.push_back({mid,box.hi,halves.second});
            pending.push_back({box.lo,mid,halves.first});
        }
    };
    for(bool reciprocal_chart:{false,true}) {
        double lower=-1.,upper=1.;
        if(options.inclusion) {
            // A root on this half-circle satisfies t = y / (R+x) in
            // chart coordinates, where x >= 0. Enclose t for the entire
            // certified component before constructing a root polynomial.
            const auto& disk=*options.inclusion;
            const double sign=reciprocal_chart?-1.:1.;
            const I<double> radius(-disk.radius,disk.radius);
            const auto x=I<double>(sign*disk.center.real())+radius;
            const auto y=I<double>(sign*disk.center.imag())+radius;
            if(x.valid() && x.hi<0)continue;
            const auto den=I<double>(R)+I<double>(std::max(0.,x.lo),x.hi);
            if(den.valid() && den.lo>0) {
                const auto t=y*physical_detail::reciprocal_value(den);
                if(t.valid()){
                    lower=std::max(lower,t.lo);upper=std::min(upper,t.hi);
                    if(lower>upper)continue;
                    if(lower==upper){lower=-1.;upper=1.;}
                }
            }
        }
        const auto power=chart(coefficients,reciprocal_chart);
        std::vector<std::pair<double,double>> fast_roots;int fast_work=0;
        if(options.fast_roots && monotone_roots(power,6,lower,upper,std::max(options.endpoint_tolerance*.5,1e-7),fast_roots,fast_work,options.maximum_boxes,options.uniform_shortcuts)) {
            out.double_boxes+=fast_work;
            for(auto root:fast_roots) {
                double lo=root.first,hi=root.second;
                if(contract_physical(R,p,reciprocal_chart,lo,hi,options.endpoint_tolerance))accept(lo,hi,reciprocal_chart);
                else isolate_quad(lo,hi,reciprocal_chart);
            }
            if(failed)break;
            continue;
        }
        struct Box {double lo,hi;Polynomial<double> b;};
        std::vector<Box> pending{{lower,upper,restrict(power,lower,upper)}};
        while(!pending.empty() && !failed) {
            auto box=pending.back();pending.pop_back();++out.double_boxes;
            if(out.double_boxes+out.quad_boxes>options.maximum_boxes) {
                out.reason="box_budget";failed=true;break;
            }
            const int n=variations(box.b);
            if(n<0 || box.b[0].sign()==0 || box.b[6].sign()==0) {
                isolate_quad(box.lo,box.hi,reciprocal_chart);continue;
            }
            if(n==0)continue;
            if(options.fast_roots && n==1 && box.b[0].sign()*box.b[6].sign()==-1) {
                double lo=box.lo,hi=box.hi;
                if(contract_physical(R,p,reciprocal_chart,lo,hi,options.endpoint_tolerance) ||
                   contract_root(power,lo,hi,options.endpoint_tolerance)) {
                    accept(lo,hi,reciprocal_chart);continue;
                }
            }
            if(n==1 && box.b[0].sign()*box.b[6].sign()==-1 &&
               angle(box.hi,reciprocal_chart)-angle(box.lo,reciprocal_chart)<=options.endpoint_tolerance) {
                accept(box.lo,box.hi,reciprocal_chart);continue;
            }
            const double mid=box.lo+(box.hi-box.lo)*.5;
            if(!(mid>box.lo && mid<box.hi)) {
                isolate_quad(box.lo,box.hi,reciprocal_chart);continue;
            }
            auto halves=split(box.b);
            pending.push_back({mid,box.hi,halves.second});
            pending.push_back({box.lo,mid,halves.first});
        }
        if(failed)break;
    }
    if(failed)return out;
    return finish_topology(std::move(out),R,p,options);
}
} // namespace lcbinint::algebraic_boundary::triple
#if defined(__GNUC__)
#pragma GCC pop_options
#endif
