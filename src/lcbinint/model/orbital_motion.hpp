#pragma once

#include "lcbinint/model/lens_parameters.hpp"
#include "lcbinint/types.hpp"

namespace lcbinint::model {

// Eccentric anomaly increment modulo a full turn, with b=e cos(E0)
// and c=e sin(E0). Returns NaN for invalid or unresolved orbits.
double kepler_increment(double mean, double b, double c);

struct OrbitalState {
    double separation = 1.0;
    double angle = 0.0;
    double line_of_sight_separation = 0.0;
};

OrbitalState circular_orbital_motion_3d(
    double time,
    double separation,
    double angle,
    double w1,
    double w2,
    double w3,
    double reference_time);

OrbitalState kepler_orbital_motion_3d(
    double time,
    double separation,
    double angle,
    double w1,
    double w2,
    double w3,
    double szs,
    double ar,
    double reference_time);

bool kepler_orbit_is_valid(
    double w1,
    double w2,
    double w3,
    double szs,
    double ar);

bool projected_separation_varies(const LensParameters& params);

OrbitalState orbital_state(const LensParameters& params, double time);
SourcePosition rotate_source_to_orbital_frame(SourcePosition source, double angle_delta);

} // namespace lcbinint::model
