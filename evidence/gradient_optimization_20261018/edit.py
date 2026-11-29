from pathlib import Path
R=Path(__file__).resolve().parents[2]
def edit(n,f):
 p=R/n;p.write_text(f(p.read_text()))
# Try the existing certified smooth coordinate before a regular-chart retry
# whose result the caller would otherwise immediately replace.
p=R/'src/lcbinint/magnification/algebraic_boundary/fused_gradient.hpp';s=p.read_text().replace('#include <array>','#include <array>\n#include <functional>');s=s.replace('const FusedGradientOptions& options={});','const FusedGradientOptions& options={},\n    const std::function<bool(FusedGradientResult&)>& smooth_repair={});');p.write_text(s)
p=R/'src/lcbinint/magnification/algebraic_boundary/fused_gradient.cpp';s=p.read_text().replace('const std::vector<std::array<double,2>>& image_seeds,const FusedGradientOptions& options) {','const std::vector<std::array<double,2>>& image_seeds,const FusedGradientOptions& options,\n    const std::function<bool(FusedGradientResult&)>& smooth_repair) {')
a=s.index('    FusedGradientResult out;');b=s.index('    return out;',a)+len('    return out;');body=s[a:b];s=s[:a]+'    return export_result();'+s[b:]
needle='    if(isolated_edge_contact) {'
insert='''    const auto export_result=[&]() {
'''+body+'''
    };
    // Use the same smooth-disk certificate and quadrature as the caller's
    // late repair. If it succeeds, no discarded regular-chart solve is needed.
    if(smooth_repair && (isolated_edge_contact ||
       kernel::fused_gradient::reliability_retry_used ||
       !gradients_usable(result.integral))) {
        auto candidate=export_result();
        if(smooth_repair(candidate))return candidate;
    }
'''
s=s.replace(needle,insert+needle,1);p.write_text(s)
p=R/'src/lcbinint/magnification/finite_source_magnifier.cpp';s=p.read_text();needle='''            integral = algebraic_boundary::epoch_fused_gradient(
                params, settings_.limb_darkening_c, positions, options);
            if (integral.reliability_retried || !std::all_of(''';repl='''            bool repair_attempted = false;
            const auto repair_smooth = [&](algebraic_boundary::FusedGradientResult& candidate) {
                repair_attempted = true;
                smooth_chart = algebraic_boundary::source_disk_detail::evaluate(
                    params, settings_.limb_darkening_c, options, *this, point_magnifier,
                    candidate, smooth_images, true);
                return smooth_chart;
            };
            integral = algebraic_boundary::epoch_fused_gradient(
                params, settings_.limb_darkening_c, positions, options, repair_smooth);
            if (!smooth_chart && !repair_attempted && (integral.reliability_retried || !std::all_of(''';assert needle in s;s=s.replace(needle,repl);s=s.replace('''                    [](bool valid) { return valid; })) {
                smooth_chart = algebraic_boundary::source_disk_detail::evaluate(''','''                    [](bool valid) { return valid; }))) {
                smooth_chart = algebraic_boundary::source_disk_detail::evaluate(''',1);p.write_text(s)
# Optional handoff of the same physical images used by the value stencil.
p=R/'src/lcbinint/magnification/point_source_magnifier.hpp';s=p.read_text();s=s.replace('double* magnifications,\n        std::size_t count) const;', 'double* magnifications,\n        std::size_t count,\n        std::vector<BinaryImage>* images = nullptr) const;',1);p.write_text(s)
p=R/'src/lcbinint/magnification/point_source_magnifier.cpp';s=p.read_text();a=s.index('void PointSourceMagnifier::binary_mag0_batch(');b=s.index('std::vector<BinaryImage> PointSourceMagnifier::binary_images',a);chunk=s[a:b].replace('std::size_t count) const','std::size_t count,\n    std::vector<BinaryImage>* images) const');old='        magnifications[i] = point_source_result_from_roots(geometry, roots).magnification;';new='''        if (images) {
            const auto selected = select_physical_roots(geometry, roots);
            magnifications[i] = point_source_result_from_roots(geometry, roots, &selected).magnification;
            auto& physical = images[i];
            physical.clear(); physical.reserve(5);
            for (std::size_t j = 0; j < roots.size(); ++j) if (selected.physical[j])
                physical.push_back({{roots[j].re, roots[j].im},
                    jacobian_determinant(geometry, roots[j])});
        } else {
            magnifications[i] = point_source_result_from_roots(geometry, roots).magnification;
        }''';assert old in chunk;chunk=chunk.replace(old,new);s=s[:a]+chunk+s[b:];p.write_text(s)
p=R/'src/lcbinint/magnification/algebraic_boundary_autodiff.hpp';s=p.read_text().replace('#include "lcbinint/types.hpp"','#include "lcbinint/types.hpp"\n#include "lcbinint/magnification/point_source_magnifier.hpp"');s=s.replace('    bool use_hexadecapole,\n    double authoritative_magnification);','    bool use_hexadecapole,\n    double authoritative_magnification,\n    const std::array<std::vector<BinaryImage>, 13>* image_stencil = nullptr);');p.write_text(s)
p=R/'src/lcbinint/magnification/algebraic_boundary_autodiff.cpp';s=p.read_text().replace('    bool use_hexadecapole,\n    double authoritative_magnification)','    bool use_hexadecapole,\n    double authoritative_magnification,\n    const std::array<std::vector<BinaryImage>, 13>* image_stencil)');needle='''        const auto images =
            point_magnifier.binary_images(abs_sep, abs_q, s);
        return binary_point_mag_jet(g, images);''';repl='''        if (image_stencil) {
            std::size_t index = 0;
            if (ux != 0.0 || uy != 0.0) {
                const bool diagonal = ux != 0.0 && uy != 0.0;
                const int quadrant = diagonal ? (uy > 0 ? (ux > 0 ? 0 : 1) : (ux < 0 ? 2 : 3))
                    : ux > 0 ? 0 : uy > 0 ? 1 : ux < 0 ? 2 : 3;
                const int ring = diagonal ? 2 : (std::abs(ux) == 0.5 || std::abs(uy) == 0.5) ? 1 : 0;
                index = 1 + 3 * quadrant + ring;
            }
            return binary_point_mag_jet(g, (*image_stencil)[index]);
        }
        const auto images = point_magnifier.binary_images(abs_sep, abs_q, s);
        return binary_point_mag_jet(g, images);''';assert needle in s;s=s.replace(needle,repl);p.write_text(s)
p=R/'src/lcbinint/magnification/finite_source_magnifier.hpp';s=p.read_text();s=s.replace('autodiff::AlgebraicBoundaryJacobian* jacobian_out = nullptr) const;','autodiff::AlgebraicBoundaryJacobian* jacobian_out = nullptr,\n        std::array<std::vector<BinaryImage>, 13>* image_stencil = nullptr) const;',1);p.write_text(s)
p=R/'src/lcbinint/magnification/finite_source_magnifier.cpp';s=p.read_text();# binary_mag definition only, not deep_solve
idx=s.index('FiniteSourceResult FiniteSourceMagnifier::binary_mag(');pos=s.index('autodiff::AlgebraicBoundaryJacobian* jacobian_out) const',idx);s=s[:pos]+s[pos:].replace('autodiff::AlgebraicBoundaryJacobian* jacobian_out) const','autodiff::AlgebraicBoundaryJacobian* jacobian_out,\n    std::array<std::vector<BinaryImage>, 13>* image_stencil) const',1)
s=s.replace('    autodiff::AlgebraicBoundaryJacobian jacobian;\n    jacobian.jacobian.fill','    autodiff::AlgebraicBoundaryJacobian jacobian;\n    std::array<std::vector<BinaryImage>, 13> image_stencil;\n    jacobian.jacobian.fill',1).replace('barycentric_frame, false, &jacobian);','barycentric_frame, false, &jacobian, &image_stencil);',1).replace('true, value.magnification);\n    }\n    if (!std::isfinite(value.magnification)', 'true, value.magnification, &image_stencil);\n    }\n    if (!std::isfinite(value.magnification)',1)
# Add handoff only to binary hex and optional batch outputs; default paths do no extra work.
a=s.index('HexResult hexadecapole_binary(');b=s.index('HexResult hexadecapole_triple(',a);chunk=s[a:b].replace('const double* known_point_magnification = nullptr)','const double* known_point_magnification = nullptr,\n    std::array<std::vector<BinaryImage>, 13>* image_stencil = nullptr)');chunk=chunk.replace('    point_magnifier.binary_mag0_batch(','''    if (image_stencil)
        (*image_stencil)[0] = point_magnifier.binary_images(separation, mass_ratio, source);
    point_magnifier.binary_mag0_batch(''').replace('        sample_sources.size());','        sample_sources.size(), image_stencil ? image_stencil->data() + 1 : nullptr);');s=s[:a]+chunk+s[b:]
idx=s.index('FiniteSourceResult FiniteSourceMagnifier::binary_mag(');s=s[:idx]+s[idx:].replace('            known_point);','            known_point, image_stencil);',1);p.write_text(s)
