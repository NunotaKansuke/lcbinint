#pragma once

#include "radial_support_seeds.hpp"
#include "bounded_radial_roots.hpp"
#include "radial_support_plan_types.hpp"
#include "triple/coefficient_ball.hpp"

namespace lcbinint::algebraic_boundary::exact_support_detail {

// Rees classification for a quartic with a positive discriminant and a
// nonzero leading coefficient. Sign returns -1, 0, 1 or 2 (undetermined).
template<class T,class Sign>
inline int positive_quartic_count(const std::array<T,5>& p,Sign sign) {
    const auto& [e,d,c,b,a]=p;
    const auto a2=a*a,b2=b*b;
    const int ps=sign(T(8)*a*c-T(3)*b2);
    if(ps==1 || ps==0)return 0;
    const int ds=sign(T(16)*a2*(T(4)*a*e-c*c-b*d)+b2*(T(16)*a*c-T(3)*b2));
    if(ds==0 || ds==1)return 0;
    return ps==-1 && ds==-1?4:-1;
}

inline int exact_angular_count(std::array<Dyadic,5> p, int discriminant_sign) {
    if(p[4].n == 0) {
        p = {p[4], -p[3], p[2], -p[1], p[0]};
        if(p[4].n == 0) return -1;
    }
    if(discriminant_sign < 0) return 2;
    if(discriminant_sign == 0) return -1;
    return positive_quartic_count(p,[](const Dyadic& x){return boost::multiprecision::sign(x.n);});
}

// Each gap inherits the discriminant sign of its exact isolating box.
// Use interval-enclosed coefficient signs for common positive gaps, keeping
// exact dyadic classification for uncertain signs and reciprocal charts.
inline int positive_gap_crossings(double radius,const PrimaryFrame& pf) {
    using Ball=triple::coefficient_ball_detail::Ball<double>;
    const auto sign=[](Ball x) {
        if(std::isfinite(x.value) && std::isfinite(x.error)) {
            if(x.value>x.error)return 1;
            if(x.value< -x.error)return -1;
        }
        return 2;
    };
    const auto bounds=angular_coefficients<Ball>(radius,pf);
    if(sign(bounds[4])!=2) {
        const int n=positive_quartic_count(bounds,sign);
        if(n==4)return n;
        const int at_zero=sign(bounds[0]);
        if(n==0 && at_zero!=2)return at_zero==1?-2:0;
    }
    const auto p=angular_coefficients(radius,pf);
    const int n=exact_angular_count(p,1);
    return n==0 && p[0].n>0?-2:n;
}

inline RadialSupportPlan radial_plan(const PrimaryFrame& pf) {
    RadialSupportPlan out;
    // Reflection symmetry can give coincident radial events; keep the phase
    // enclosure route for exactly axial sources.
    if(pf.Y==0)return out;
    auto roots=radial_support_roots(pf);
    if(!roots.completed || roots.boxes.empty()) return out;
    // A one-variation box contains a simple root. Endpoint atoms need a
    // separate multiplicity argument and retain the physical-seed fallback.
    for(const auto& root:roots.boxes)
        if(root.lo == root.hi || root.lower_sign == 0 || root.upper_sign == 0) return out;
    const int power=radial_domain_power(pf);
    if(power < 0) return out;

    struct Cell {double lo,hi,witness,left_witness,right_witness; bool occupied;};
    std::vector<Cell> cells;
    auto sample=[&](double lo, double hi, int discriminant_sign) {
        if(!(hi > lo)) return false;
        const double R=std::sqrt(.5*(lo+hi));
        const __float128 square=(__float128)R*R;
        if(!(square > lo && square < hi) || R == pf.a) return false;
        int crossings=2;
        bool occupied=true;
        if(discriminant_sign > 0) {
            crossings=positive_gap_crossings(R,pf);
            if(crossings==-1)return false;
            occupied=crossings!=0;
        }
        const auto interior=[&](double candidate) {
            const __float128 square=(__float128)candidate*candidate;
            return square>lo&&square<hi&&candidate!=pf.a;
        };
        double left_witness=std::nextafter(std::sqrt(lo),INFINITY);
        double right_witness=std::nextafter(std::sqrt(hi),0.0);
        if(lo==0)left_witness=R;
        if(!interior(left_witness))left_witness=R;
        if(!interior(right_witness))right_witness=R;
        cells.push_back({lo,hi,R,left_witness,right_witness,occupied});
        for(double witness:{left_witness,R,right_witness}) {
            if(!out.radii.empty()&&out.radii.back()==witness)continue;
            out.radii.push_back(witness);
            out.crossings.push_back(crossings);
        }
        return true;
    };
    // Bernstein endpoint coefficients have the polynomial's exact sign.
    // A root-free gap inherits that sign throughout, including R*R.
    double left=0;
    for(const auto& root:roots.boxes) {
        if(!sample(left,root.lo,root.lower_sign)) return out;
        left=root.hi;
    }
    if(!sample(left,std::ldexp(1.,power),
               roots.boxes.back().upper_sign)) return out;

    for(std::size_t i=0;i<cells.size();++i) {
        if(!cells[i].occupied) continue;
        const auto begin=i;
        while(i+1 < cells.size() && cells[i+1].occupied) ++i;
        if(begin == 0 || i+1 == cells.size()) return out;
        out.brackets.push_back({cells[begin].witness,
            cells[i].witness, cells[begin-1].right_witness,
            cells[i+1].left_witness});
    }
    out.completed=!out.brackets.empty();
    return out;
}

} // namespace lcbinint::algebraic_boundary::exact_support_detail
