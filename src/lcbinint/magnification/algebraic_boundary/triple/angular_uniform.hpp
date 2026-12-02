#pragma once
#include "geometry.hpp"
#include <optional>

namespace lcbinint::algebraic_boundary::triple {
struct AngularUniformValue {
    double magnification;
    double estimated_error;
    int evaluations;
    int refinements;
};
std::optional<AngularUniformValue> polar_contact_value(Geometry geometry, double atol, double rtol,
    std::array<double,8>* gradient=nullptr);
std::optional<AngularUniformValue> bounded_limb_disk_value(
    const Geometry& geometry, double limb, double atol, double rtol,
    std::array<double,8>* gradient=nullptr);
std::optional<AngularUniformValue> angular_uniform_value(
    const Geometry& geometry, double atol, double rtol, std::array<double,8>* gradient=nullptr);
}
