from pathlib import Path
p=Path('python/lcbinint/__init__.py');s=p.read_text();s=s.replace('def _evaluate_values(self, times, merged, *, with_gradient=False):','def _evaluate_values(self, times, merged, *, with_gradient=False, with_diagnostics=True):')
s=s.replace('self, time_array, merged, with_gradient=with_gradient\n            )','self, time_array, merged, with_gradient=with_gradient,\n                with_diagnostics=with_diagnostics,\n            )')
s=s.replace('times, merged, with_gradient=native_algebraic_gradient\n        )','times, merged, with_gradient=native_algebraic_gradient,\n            with_diagnostics=with_diagnostics,\n        )');p.write_text(s)
p=Path('python/lcbinint/algebraic_boundary.py');s=p.read_text().replace('curve, times, params=None, *, mu_atol=None, mu_rtol=None, with_gradient=False\n','curve, times, params=None, *, mu_atol=None, mu_rtol=None, with_gradient=False,\n    with_diagnostics=True,\n')
s=s.replace('t, values, requested_atol, requested_rtol, bool(with_gradient)\n','t, values, requested_atol, requested_rtol, bool(with_gradient),\n        bool(with_diagnostics),\n');s=s.replace('output["stop"] = list(output["stop"])','if "stop" in output:\n            output["stop"] = list(output["stop"])');s=s.replace('output["finite_source_method_name"] = list(\n            output["finite_source_method_name"]\n        )','if "finite_source_method_name" in output:\n            output["finite_source_method_name"] = list(output["finite_source_method_name"])');p.write_text(s)
p=Path('python/bind_lc.cpp');s=p.read_text();s=s.replace('const lcbi_params& params, double mu_atol, double mu_rtol);','const lcbi_params& params, double mu_atol, double mu_rtol,\n    bool with_diagnostics = true);',1)
s=s.replace('const lcbi_params& params, double mu_atol, double mu_rtol)\n{\n    const auto tv = times_from_array(times);','const lcbi_params& params, double mu_atol, double mu_rtol,\n    bool with_diagnostics)\n{\n    const auto tv = times_from_array(times);',1)
s=s.replace('tv, params, plan, &epoch_seconds);\n    }\n\n    using Method', 'tv, params, plan, with_diagnostics ? &epoch_seconds : nullptr);\n    }\n\n    using Method',1)
needle='''    using Method = lcbinint::magnification::FiniteSourceMethod;
    std::vector<double> magnifications, point_source_magnifications, errors;'''
replacement='''    using Method = lcbinint::magnification::FiniteSourceMethod;
    if (!with_diagnostics) {
        const auto count = results.size();
        py::array_t<double> mu(count), point_mu(count);
        py::array_t<bool> values_ok(count), fully_ok(count), support(count);
        py::array_t<bool> seeds(count), discovery(count);
        py::array_t<int> methods(count);
        for (std::size_t i = 0; i < count; ++i) {
            const auto& result = results[i];
            const bool integral = result.finite_source_method ==
                static_cast<int>(Method::algebraic_boundary);
            const bool converged = result.status == lcbinint::EvaluationStatus::ok &&
                result.finite_source_converged;
            mu.mutable_data()[i] = std::isfinite(result.magnification)
                ? result.magnification : result.finite_source_magnification;
            point_mu.mutable_data()[i] = result.point_source_magnification;
            values_ok.mutable_data()[i] = integral
                ? result.finite_source_value_converged : converged;
            fully_ok.mutable_data()[i] = converged;
            support.mutable_data()[i] = result.integral_support_certified;
            seeds.mutable_data()[i] = result.seed_support_proven;
            discovery.mutable_data()[i] = result.frontier_discovery_completed;
            methods.mutable_data()[i] = result.finite_source_method;
        }
        py::dict output;
        output["mu"] = std::move(mu);
        output["point_source_magnification"] = std::move(point_mu);
        output["value_converged"] = std::move(values_ok);
        output["fully_converged"] = std::move(fully_ok);
        output["support_certified"] = std::move(support);
        output["seed_support_proven"] = std::move(seeds);
        output["frontier_discovery_completed"] = std::move(discovery);
        output["finite_source_method"] = std::move(methods);
        return output;
    }
    std::vector<double> magnifications, point_source_magnifications, errors;'''
assert s.count(needle)==1;s=s.replace(needle,replacement)
s=s.replace('double mu_atol, double mu_rtol, bool with_gradient) {','double mu_atol, double mu_rtol, bool with_gradient, bool with_diagnostics) {',1)
s=s.replace('lc, times, params_from_dict(d), mu_atol, mu_rtol);\n            },\n            py::arg("times"), py::arg("params"), py::arg("mu_atol"),\n            py::arg("mu_rtol"), py::arg("with_gradient") = false)','lc, times, params_from_dict(d), mu_atol, mu_rtol, with_diagnostics);\n            },\n            py::arg("times"), py::arg("params"), py::arg("mu_atol"),\n            py::arg("mu_rtol"), py::arg("with_gradient") = false,\n            py::arg("with_diagnostics") = true)',1);p.write_text(s)
p=Path('src/lcbinint/lc/light_curve.cpp');s=p.read_text();old='''        const auto started = std::chrono::steady_clock::now();
        results.push_back(lens_model.magnification(times[i], plan[i]));''';new='''        const auto started = epoch_seconds != nullptr
            ? std::chrono::steady_clock::now()
            : std::chrono::steady_clock::time_point{};
        results.push_back(lens_model.magnification(times[i], plan[i]));''';assert s.count(old)==1;p.write_text(s.replace(old,new))
