#pragma once

namespace lcbinint::ray_experiment {
// A nested extension of G7/K15, distinct from the usual G15/K31.
// The 16 new abscissae are the roots of the monic even polynomial E16
// for which P15*E16 is orthogonal to degrees 0..15 on [-1,1]. P15 is
// the node polynomial of K15. Matching the even moments through degree
// 30 then gives these positive weights and exactness through degree 47.
// Even indices reuse the original K15 nodes. See test_core for moments.
struct ExtendedAngularRule {
    static constexpr double nodes[]{
        0.0, 0.10452827381078071, 0.20778495500789848, 0.3085792479105878,
        0.4058451513773972, 0.498636786552832, 0.5860872354676911, 0.6673480981043002,
        0.7415311855993945, 0.8076889391724376, 0.8648644233597691, 0.9122048827832628,
        0.9491079123427585, 0.9753835882088934, 0.9914553711208126, 0.9986871096784667};
    static constexpr double weights[]{
        0.10474321356480584, 0.10409995547269736, 0.10221418000570275, 0.09919685766743291,
        0.09517802993183068, 0.0902618021465586, 0.08449876530124302, 0.07787534711524599,
        0.07033204641040065, 0.061821985645449856, 0.05238437082098269, 0.042193500584546594,
        0.03157770621704586, 0.021039446258726797, 0.011319468444683435, 0.003634931195049884};
    // Largest inherited weight ratio is below 0.501. A single upper
    // bound propagates the nonnegative error sums without storing each one.
    static constexpr double inherited_bound=.501;
};
} // namespace lcbinint::ray_experiment
