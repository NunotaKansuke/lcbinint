"""Differentiable microlensing trajectories with higher-order effects.

The functions in this module intentionally stop at geometry.  JAX constructs
``source_x(t)``, ``source_y(t)``, and ``separation(t)``; the fused C++ inverse-
ray trajectory kernel then differentiates magnification with respect to those
three quantities.  JAX applies the remaining chain rule to physical event,
parallax, lens-orbit, and xallarap parameters.
"""

from importlib import resources
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

_PI = np.pi
_DEGREE_TO_RADIAN = _PI / 180.0
_RJD_ORIGIN = 2450000.0
_AU_LIGHT_TRAVEL_DAYS = 0.005775518331436995
_BRANCH_EPS = 1.0e-8


class OrbitalState(NamedTuple):
    """Projected two-body state in Einstein-radius units."""

    separation: jax.Array
    angle: jax.Array
    line_of_sight_separation: jax.Array
    valid: jax.Array


class EarthEphemeris(NamedTuple):
    """Earth barycentric state table in AU and AU/day."""

    time: jax.Array
    position: jax.Array
    velocity: jax.Array


class TrajectoryGeometry(NamedTuple):
    """Per-epoch binary-lens geometry accepted by the fused trajectory FFI."""

    source_x: jax.Array
    source_y: jax.Array
    separation: jax.Array
    lens_angle: jax.Array
    line_of_sight_separation: jax.Array
    valid: jax.Array


class BinarySourceTrajectory(NamedTuple):
    """Lens-frame trajectories of both members of a binary source."""

    source1: TrajectoryGeometry
    source2: TrajectoryGeometry


class HigherOrderMagnificationResult(NamedTuple):
    """A fused magnification result together with its physical geometry."""

    magnification: object
    geometry: TrajectoryGeometry


class BinarySourceMagnificationResult(NamedTuple):
    """Flux-weighted binary-source result and both component evaluations."""

    total: jax.Array
    source1: HigherOrderMagnificationResult
    source2: HigherOrderMagnificationResult
    flux_ratio: jax.Array


def _safe_sqrt(value):
    return jnp.sqrt(jnp.maximum(value, 0.0))


def _normalize(value):
    norm = _safe_sqrt(jnp.sum(value * value, axis=-1, keepdims=True))
    return value / jnp.where(norm > 0.0, norm, jnp.nan)


@jax.custom_jvp
def _kepler_increment(mean, b, c):
    """Solve the monotone relative Kepler equation on one turn."""
    dtype = jnp.result_type(mean, b, c, 1.0)
    mean, b, c = jnp.broadcast_arrays(*(jnp.asarray(x, dtype=dtype) for x in (mean, b, c)))
    turn = 2.0 * _PI
    mean = mean - turn * jnp.rint(mean / turn)
    eps = 4.0 * jnp.finfo(mean.dtype).eps
    valid = jnp.isfinite(mean) & (b*b + c*c < 1.0)

    def pending(state):
        i, _, _, _, active = state
        return (i < 96) & jnp.any(active)

    def step(state):
        i, lo, hi, d, active = state
        sn, cs = jnp.sin(d), jnp.cos(d)
        versine = 2.0 * jnp.sin(0.5*d)**2
        # Avoid loss of the cubic term close to periapsis.
        u = d*d
        cubic = d*u*(1/6 - u*(1/120 - u*(1/5040 - u*(1/362880 - u/39916800))))
        small = (b > 0.9) & (jnp.abs(d) < 0.125)
        residual = jnp.where(small, (1-b)*d + b*cubic + c*versine - mean,
                             (d-mean) - b*sn + c*versine)
        slope = jnp.where(small, (1-b) + b*versine, 1-b*cs) + c*sn
        lo = jnp.where(residual < 0, d, lo)
        hi = jnp.where(residual > 0, d, hi)
        mid = 0.5*(lo+hi)
        denom = slope*slope - 0.5*residual*(b*sn + c*cs)
        trial = d - residual*slope / jnp.where(denom > 0, denom, 1.0)
        halley = (i < 12) & (slope > 0) & (denom > 0) & (trial >= lo) & (trial <= hi)
        done = ((residual == 0) | (mid == lo) | (mid == hi)
                | (halley & (jnp.abs(trial-d) <= eps*jnp.abs(d))))
        update = jnp.where(halley, trial, mid)
        d = jnp.where(active & (residual != 0), update, d)
        return i+1, lo, hi, d, active & ~done

    initial = (0, mean-2., mean+2., mean, valid & (mean != 0))
    _, _, _, result, unresolved = jax.lax.while_loop(pending, step, initial)
    return jnp.where(valid & ~unresolved, result, jnp.nan)


@_kepler_increment.defjvp
def _kepler_increment_jvp(primals, tangents):
    mean, b, c = primals
    dmean, db, dc = tangents
    d = _kepler_increment(mean, b, c)
    sn = jnp.sin(d)
    versine = 2.0 * jnp.sin(0.5*d)**2
    slope = jnp.where(b > 0.9, (1-b) + b*versine, 1-b*jnp.cos(d)) + c*sn
    return d, (dmean + sn*db - versine*dc) / slope


def _solve_kepler(mean_anomaly, eccentricity):
    return _kepler_increment(mean_anomaly, eccentricity, 0.0)


def circular_orbital_motion(
    time,
    separation,
    angle,
    w1,
    w2,
    w3,
    reference_time,
):
    """Match lcbinint's circular 3-D lens-orbit parameterization."""

    time = jnp.asarray(time)
    w13_squared = w1 * w1 + w3 * w3
    inclined = w13_squared > _BRANCH_EPS * _BRANCH_EPS
    # Keep unused inclined-branch norms away from sqrt(0): reverse mode can
    # otherwise propagate 0*inf through a selected face-on/zero-speed branch.
    safe_w13 = jnp.sqrt(jnp.where(inclined, w13_squared, 1.0))
    w123_squared = w13_squared + w2 * w2
    w123 = jnp.sqrt(jnp.where(w123_squared > 0.0, w123_squared, 1.0))
    w3_effective = jnp.maximum(w3, _BRANCH_EPS)
    inclined_frequency = w3_effective * w123 / safe_w13
    cos_inclination = jnp.clip(
        w2 * w3_effective / (safe_w13 * jnp.maximum(w123, _BRANCH_EPS)),
        -1.0,
        1.0,
    )
    inclination = jnp.where(inclined, jnp.arccos(cos_inclination), 0.0)
    phase0 = jnp.where(
        inclined,
        jnp.arctan2(-w1 * w123, w3_effective * safe_w13),
        0.0,
    )
    frequency = jnp.where(inclined, inclined_frequency, w2)

    cos_phase0 = jnp.cos(phase0)
    sin_phase0 = jnp.sin(phase0)
    cos_inclination = jnp.cos(inclination)
    sin_inclination = jnp.sin(inclination)
    denominator0 = _safe_sqrt(
        cos_phase0 * cos_phase0
        + cos_inclination * cos_inclination * sin_phase0 * sin_phase0
    )
    true_separation = separation / denominator0

    cos_angle0 = jnp.cos(angle)
    sin_angle0 = jnp.sin(angle)
    cos_node = (
        cos_phase0 * cos_angle0
        + cos_inclination * sin_angle0 * sin_phase0
    ) / denominator0
    sin_node = (
        cos_phase0 * sin_angle0
        - cos_inclination * cos_angle0 * sin_phase0
    ) / denominator0

    phase = frequency * (time - reference_time) + phase0
    cos_phase = jnp.cos(phase)
    sin_phase = jnp.sin(phase)
    denominator = _safe_sqrt(
        cos_phase * cos_phase
        + cos_inclination * cos_inclination * sin_phase * sin_phase
    )
    projected_separation = true_separation * denominator
    sin_angle = (
        cos_phase * sin_node + cos_inclination * sin_phase * cos_node
    ) / denominator
    cos_angle = (
        cos_phase * cos_node - cos_inclination * sin_phase * sin_node
    ) / denominator
    projected_angle = jnp.arctan2(sin_angle, cos_angle)
    line_of_sight = true_separation * sin_inclination * sin_phase
    valid = (
        jnp.isfinite(projected_separation)
        & jnp.isfinite(projected_angle)
        & (projected_separation > 0.0)
    )
    return OrbitalState(
        projected_separation,
        projected_angle,
        line_of_sight,
        valid,
    )


def kepler_orbital_motion(
    time,
    separation,
    angle,
    w1,
    w2,
    w3,
    line_of_sight_ratio,
    semimajor_axis_ratio,
    reference_time,
):
    """Match lcbinint's bound Kepler orbit defined by its reference state."""

    time = jnp.asarray(time)
    ar = semimajor_axis_ratio + _BRANCH_EPS
    szs = line_of_sight_ratio
    r2 = 1.0 + szs*szs
    speed2 = (w1*w1 + w3*w3) + w2*w2
    mean_motion = _safe_sqrt(speed2 / ((2.0*ar-1.0)*r2)) / ar
    # e*cos(E0), e*sin(E0) stay smooth at both apsides and at e=0.
    b = 1.0 - 1.0/ar
    c = (w1 + szs*w3) / (mean_motion*ar*ar*r2)
    d = _kepler_increment(mean_motion*(time-reference_time), b, c)
    versine = 2.0 * jnp.sin(0.5*d)**2
    f = 1.0 - ar*versine
    g = ((1.0-b)*jnp.sin(d) + c*versine) / mean_motion
    x, y = f + w1*g, w2*g
    projected_separation = separation * _safe_sqrt(x*x + y*y)
    projected_angle = angle + jnp.arctan2(y, x)
    line_of_sight = separation * (szs*f + w3*g)
    valid_geometry = (
        jnp.isfinite(mean_motion)
        & (mean_motion > 0.0)
        & ((w2 != 0.0) | (szs*w1 != w3))
        & (b*b + c*c < 1.0)
        & (semimajor_axis_ratio > 0.5)
    )
    valid = (
        valid_geometry
        & jnp.isfinite(projected_separation)
        & jnp.isfinite(projected_angle)
        & (projected_separation > 0.0)
    )
    return OrbitalState(
        jnp.where(valid, projected_separation, jnp.nan),
        jnp.where(valid, projected_angle, jnp.nan),
        jnp.where(valid, line_of_sight, jnp.nan),
        valid,
    )


def _sky_basis(ra_degrees, dec_degrees):
    ra = ra_degrees * _DEGREE_TO_RADIAN
    dec = dec_degrees * _DEGREE_TO_RADIAN
    event = jnp.asarray(
        (jnp.cos(ra) * jnp.cos(dec), jnp.sin(ra) * jnp.cos(dec), jnp.sin(dec))
    )
    east = _normalize(jnp.cross(jnp.asarray((0.0, 0.0, 1.0)), event))
    north = jnp.cross(event, east)
    return event, north, east


def _hermite_interpolate(times, values, derivatives, query_time):
    """Evaluate a clamped cubic Hermite table at one or more epochs."""

    times = jnp.asarray(times)
    query_time = jnp.asarray(query_time)
    upper = jnp.searchsorted(times, query_time, side="right")
    upper = jnp.clip(upper, 1, times.shape[0] - 1)
    lower = upper - 1
    query = jnp.clip(query_time, times[0], times[-1])
    t0 = jnp.take(times, lower, axis=0)
    t1 = jnp.take(times, upper, axis=0)
    y0 = jnp.take(values, lower, axis=0)
    y1 = jnp.take(values, upper, axis=0)
    d0 = jnp.take(derivatives, lower, axis=0)
    d1 = jnp.take(derivatives, upper, axis=0)
    interval = t1 - t0
    u = (query - t0) / interval
    u2 = u * u
    u3 = u2 * u
    h00 = 2.0 * u3 - 3.0 * u2 + 1.0
    h10 = u3 - 2.0 * u2 + u
    h01 = -2.0 * u3 + 3.0 * u2
    h11 = u3 - u2
    dh00 = (6.0 * u2 - 6.0 * u) / interval
    dh10 = 3.0 * u2 - 4.0 * u + 1.0
    dh01 = (-6.0 * u2 + 6.0 * u) / interval
    dh11 = 3.0 * u2 - 2.0 * u
    value = (
        h00[..., None] * y0
        + h10[..., None] * interval[..., None] * d0
        + h01[..., None] * y1
        + h11[..., None] * interval[..., None] * d1
    )
    derivative = (
        dh00[..., None] * y0
        + dh10[..., None] * d0
        + dh01[..., None] * y1
        + dh11[..., None] * d1
    )
    return value, derivative


def _three_point_derivative(x0, x1, x2, y0, y1, y2, x):
    w0 = (2.0 * x - x1 - x2) / ((x0 - x1) * (x0 - x2))
    w1 = (2.0 * x - x0 - x2) / ((x1 - x0) * (x1 - x2))
    w2 = (2.0 * x - x0 - x1) / ((x2 - x0) * (x2 - x1))
    return w0[..., None] * y0 + w1[..., None] * y1 + w2[..., None] * y2


def _estimate_ephemeris_velocity(times, positions):
    """Estimate spacecraft table tangents without changing its public format."""

    times = jnp.asarray(times)
    positions = jnp.asarray(positions)
    if times.shape[0] == 2:
        slope = (positions[1] - positions[0]) / (times[1] - times[0])
        return jnp.stack((slope, slope), axis=0)
    left = _three_point_derivative(
        times[0], times[1], times[2], positions[0], positions[1], positions[2], times[0]
    )
    interior = _three_point_derivative(
        times[:-2],
        times[1:-1],
        times[2:],
        positions[:-2],
        positions[1:-1],
        positions[2:],
        times[1:-1],
    )
    last = times.shape[0] - 1
    right = _three_point_derivative(
        times[last - 2],
        times[last - 1],
        times[last],
        positions[last - 2],
        positions[last - 1],
        positions[last],
        times[last],
    )
    return jnp.concatenate((left[None, :], interior, right[None, :]), axis=0)


def _interpolate_ephemeris(ephemeris, time):
    return _hermite_interpolate(
        ephemeris.time, ephemeris.position, ephemeris.velocity, time
    )


def annual_parallax_offsets(
    time,
    pi_en,
    pi_ee,
    ra_degrees,
    dec_degrees,
    reference_time,
    ephemeris,
):
    """Return native-convention annual parallax offsets in ``(tau, beta)``."""

    time = jnp.asarray(time)
    time_offset = jnp.where(reference_time < _RJD_ORIGIN, _RJD_ORIGIN, 0.0)
    ephemeris_time = time + time_offset
    reference_ephemeris_time = reference_time + time_offset
    event, north, east = _sky_basis(ra_degrees, dec_degrees)

    def light_time_correct(observation_time):
        emit_time = observation_time
        for _ in range(5):
            position, _ = _interpolate_ephemeris(ephemeris, emit_time)
            emit_time = observation_time - (
                jnp.sum(position * event, axis=-1) * _AU_LIGHT_TRAVEL_DAYS
            )
        return emit_time

    emit_time = light_time_correct(ephemeris_time)
    reference_emit_time = light_time_correct(reference_ephemeris_time)
    position, _ = _interpolate_ephemeris(ephemeris, emit_time)
    reference_position, reference_velocity = _interpolate_ephemeris(
        ephemeris, reference_emit_time
    )
    projected_position = jnp.stack(
        (-jnp.sum(position * north, axis=-1), -jnp.sum(position * east, axis=-1)),
        axis=-1,
    )
    projected_reference = jnp.asarray(
        (
            -jnp.sum(reference_position * north),
            -jnp.sum(reference_position * east),
        )
    )
    projected_velocity = jnp.asarray(
        (
            -jnp.sum(reference_velocity * north),
            -jnp.sum(reference_velocity * east),
        )
    )
    displacement = (
        projected_position
        - projected_reference
        - (ephemeris_time - reference_ephemeris_time)[..., None]
        * projected_velocity
    )
    tau = pi_en * displacement[..., 0] + pi_ee * displacement[..., 1]
    beta = -pi_ee * displacement[..., 0] + pi_en * displacement[..., 1]
    valid = (
        (time >= ephemeris.time[0] - time_offset)
        & (time <= ephemeris.time[-1] - time_offset)
    )
    return jnp.where(valid, tau, jnp.nan), jnp.where(valid, beta, jnp.nan)


def terrestrial_parallax_offsets(
    time,
    pi_en,
    pi_ee,
    ra_degrees,
    dec_degrees,
    latitude_degrees,
    longitude_degrees,
):
    """Return the native geocentric observatory correction."""

    earth_radius_au = 4.2635212e-5
    sidereal_degrees_per_day = 360.98564736629
    time = jnp.asarray(time)
    latitude = latitude_degrees * _DEGREE_TO_RADIAN
    longitude = longitude_degrees * _DEGREE_TO_RADIAN
    julian_date = time + jnp.where(time < _RJD_ORIGIN, _RJD_ORIGIN, 0.0)
    gmst = (
        280.46061837
        + sidereal_degrees_per_day * (julian_date - 2451545.0)
    ) * _DEGREE_TO_RADIAN
    hour_angle = gmst + longitude
    telescope = earth_radius_au * jnp.stack(
        (
            jnp.cos(latitude) * jnp.cos(hour_angle),
            jnp.cos(latitude) * jnp.sin(hour_angle),
            jnp.broadcast_to(jnp.sin(latitude), time.shape),
        ),
        axis=-1,
    )
    _, north, east = _sky_basis(ra_degrees, dec_degrees)
    projected_north = -jnp.sum(telescope * north, axis=-1)
    projected_east = -jnp.sum(telescope * east, axis=-1)
    return (
        pi_en * projected_north + pi_ee * projected_east,
        -pi_ee * projected_north + pi_en * projected_east,
    )


def space_parallax_offsets(
    time,
    pi_en,
    pi_ee,
    ra_degrees,
    dec_degrees,
    ephemeris_time,
    position=None,
    velocity=None,
):
    """Return native/VBM-compatible satellite parallax offsets.

    Pass either ``(ephemeris_time, position)`` with Cartesian AU coordinates,
    or pass a native/VBM-style ``(N, 4)`` table as ``ephemeris_time`` with
    columns ``JD, RA_deg, Dec_deg, distance_AU``.
    """

    time = jnp.asarray(time)
    query_time = time + jnp.where(time < _RJD_ORIGIN, _RJD_ORIGIN, 0.0)
    ephemeris_time = jnp.asarray(ephemeris_time)
    if position is None:
        table = ephemeris_time
        if table.ndim != 2 or table.shape[1] != 4:
            raise ValueError("space ephemeris table must have shape (N, 4)")
        ephemeris_time = table[:, 0]
        satellite_ra = table[:, 1] * _DEGREE_TO_RADIAN
        satellite_dec = table[:, 2] * _DEGREE_TO_RADIAN
        distance = table[:, 3]
        along_equator = distance * jnp.cos(satellite_dec) * jnp.cos(satellite_ra)
        along_quad = distance * jnp.cos(satellite_dec) * jnp.sin(satellite_ra)
        along_north = distance * jnp.sin(satellite_dec)
        cos_obliquity = 0.9174820003578725
        sin_obliquity = 0.3977772982704228
        position = jnp.stack(
            (
                along_equator,
                along_quad * cos_obliquity + along_north * sin_obliquity,
                -along_quad * sin_obliquity + along_north * cos_obliquity,
            ),
            axis=-1,
        )
    else:
        position = jnp.asarray(position)
    if velocity is None:
        velocity = _estimate_ephemeris_velocity(ephemeris_time, position)
    else:
        velocity = jnp.asarray(velocity)
    interpolated, _ = _hermite_interpolate(
        ephemeris_time, position, velocity, query_time
    )
    cos_obliquity = 0.9174820003578725
    sin_obliquity = 0.3977772982704228
    ra = ra_degrees * _DEGREE_TO_RADIAN
    dec = dec_degrees * _DEGREE_TO_RADIAN
    object_direction = jnp.asarray(
        (
            jnp.cos(ra) * jnp.cos(dec),
            jnp.sin(ra) * jnp.cos(dec) * cos_obliquity
            + jnp.sin(dec) * sin_obliquity,
            -jnp.sin(ra) * jnp.cos(dec) * sin_obliquity
            + jnp.sin(dec) * cos_obliquity,
        )
    )
    north_2000 = jnp.asarray((0.0, sin_obliquity, cos_obliquity))
    radial = _normalize(
        -north_2000
        + object_direction * jnp.sum(north_2000 * object_direction)
    )
    tangential = jnp.cross(radial, object_direction)
    radial_projection = jnp.sum(interpolated * radial, axis=-1)
    tangential_projection = jnp.sum(interpolated * tangential, axis=-1)
    tau = pi_en * radial_projection + pi_ee * tangential_projection
    beta = pi_en * tangential_projection - pi_ee * radial_projection
    valid = (query_time >= ephemeris_time[0]) & (
        query_time <= ephemeris_time[-1]
    )
    return jnp.where(valid, tau, jnp.nan), jnp.where(valid, beta, jnp.nan)


def _keplerian_deviation(cycles, eccentricity, periapsis):
    e0 = _solve_kepler(periapsis, eccentricity)
    b = eccentricity * jnp.cos(e0)
    c = eccentricity * jnp.sin(e0)
    minor = _safe_sqrt((1.0 - eccentricity) * (1.0 + eccentricity))

    def offset(dt):
        half = 0.5 * _kepler_increment(2.0 * _PI * dt, b, c)
        chord = 2.0 * jnp.sin(half)
        return -chord * jnp.sin(e0 + half), minor * chord * jnp.cos(e0 + half)

    # Keep the native forward secant independent of the absolute date.
    step = 1.e-7
    dx, dy = offset(cycles)
    sx, sy = offset(step)
    return dx - (cycles / step) * sx, dy - (cycles / step) * sy


def xallarap_offsets(
    time,
    *,
    mode,
    xi_1,
    xi_2,
    reference_time,
    period=1.0,
    eccentricity=0.0,
    periapsis=0.0,
    w1=0.0,
    w2=0.0,
    w3=0.0,
    line_of_sight_ratio=0.0,
    semimajor_axis_ratio=1.0,
    inclination=0.0,
):
    """Return native-convention xallarap offsets in ``(tau, beta)``."""

    time = jnp.asarray(time)
    if mode in ("circular_elements", "orbital_elements"):
        active_eccentricity = (
            0.0 if mode == "circular_elements" else eccentricity
        )
        dx, displacement1 = _keplerian_deviation(
            (time - reference_time) / period, active_eccentricity, periapsis
        )
        displacement0 = jnp.sin(inclination) * dx
        return (
            xi_1 * displacement0 + xi_2 * displacement1,
            xi_2 * displacement0 - xi_1 * displacement1,
        )
    xi_separation = _safe_sqrt(xi_1 * xi_1 + xi_2 * xi_2)
    xi_angle = jnp.arctan2(xi_2, xi_1)
    if mode == "circular_velocity":
        state = circular_orbital_motion(
            time, xi_separation, xi_angle, w1, w2, w3, reference_time
        )
    elif mode == "kepler_velocity":
        state = kepler_orbital_motion(
            time,
            xi_separation,
            xi_angle,
            w1,
            w2,
            w3,
            line_of_sight_ratio,
            semimajor_axis_ratio,
            reference_time,
        )
    elif mode in ("none", None):
        return jnp.zeros_like(time), jnp.zeros_like(time)
    else:
        raise ValueError(f"unsupported xallarap mode: {mode!r}")
    return (
        state.separation * jnp.cos(state.angle),
        state.separation * jnp.sin(state.angle),
    )


def binary_lens_trajectory(
    time,
    *,
    t0,
    timescale,
    impact_parameter,
    separation,
    angle,
    reference_time=None,
    lens_orbit="static",
    g1=0.0,
    g2=0.0,
    g3=0.0,
    line_of_sight_ratio=0.0,
    semimajor_axis_ratio=1.0,
    tau_offset=0.0,
    beta_offset=0.0,
):
    """Compose source motion and an optional circular/Kepler lens orbit.

    ``tau_offset`` and ``beta_offset`` are additive arrays.  Annual,
    terrestrial, satellite-parallax, and xallarap terms can therefore be
    summed without coupling the observational geometry to the inverse-ray
    kernel.
    """

    time = jnp.asarray(time)
    reference_time = t0 if reference_time is None else reference_time
    tau = (time - t0) / timescale + tau_offset
    beta = impact_parameter + beta_offset
    if lens_orbit == "static":
        orbit = OrbitalState(
            jnp.full_like(time, separation),
            jnp.full_like(time, angle),
            jnp.zeros_like(time),
            jnp.ones_like(time, dtype=jnp.bool_),
        )
    elif lens_orbit == "circular":
        orbit = circular_orbital_motion(
            time, separation, angle, g1, g2, g3, reference_time
        )
    elif lens_orbit == "kepler":
        orbit = kepler_orbital_motion(
            time,
            separation,
            angle,
            g1,
            g2,
            g3,
            line_of_sight_ratio,
            semimajor_axis_ratio,
            reference_time,
        )
    else:
        raise ValueError(f"unsupported lens orbit: {lens_orbit!r}")
    source_x = tau * jnp.cos(orbit.angle) - beta * jnp.sin(orbit.angle)
    source_y = tau * jnp.sin(orbit.angle) + beta * jnp.cos(orbit.angle)
    valid = (
        orbit.valid
        & jnp.isfinite(source_x)
        & jnp.isfinite(source_y)
        & jnp.isfinite(orbit.separation)
    )
    return TrajectoryGeometry(
        source_x,
        source_y,
        orbit.separation,
        orbit.angle,
        orbit.line_of_sight_separation,
        valid,
    )


def binary_source_trajectories(
    time,
    *,
    t0,
    timescale,
    impact_parameter,
    separation,
    angle,
    t0_2=None,
    impact_parameter_2=None,
    source_mass_ratio=None,
    source_orbit_coordinates="none",
    xallarap_mode="none",
    xi_1=0.0,
    xi_2=0.0,
    xallarap_parameters=None,
    reference_time=None,
    tau_offset=0.0,
    beta_offset=0.0,
    **lens_orbit_parameters,
):
    """Construct native-compatible binary-source trajectories.

    ``source_orbit_coordinates="xallarap"`` treats ``xi_1, xi_2`` as the
    primary source's position about the source center of mass.
    ``"trajectory_offset"`` instead derives that state from the two tangent
    trajectories ``(t0, u0)`` and ``(t0_2, u0_2)`` at the reference epoch.
    """

    reference_time = t0 if reference_time is None else reference_time
    xallarap_parameters = (
        {} if xallarap_parameters is None else dict(xallarap_parameters)
    )
    if xallarap_mode in ("none", None):
        if t0_2 is None or impact_parameter_2 is None:
            raise ValueError("a static binary source requires t0_2 and u0_2")
        first_t0, first_u0 = t0, impact_parameter
        second_t0, second_u0 = t0_2, impact_parameter_2
        first_xi = (0.0, 0.0)
        second_xi = (0.0, 0.0)
    else:
        if source_mass_ratio is None:
            raise ValueError("xallarap requires source_mass_ratio")
        if source_orbit_coordinates == "trajectory_offset":
            if t0_2 is None or impact_parameter_2 is None:
                raise ValueError(
                    "trajectory_offset requires t0_2 and impact_parameter_2"
                )
            inverse_total_mass = 1.0 / (1.0 + source_mass_ratio)
            relative_tau = (t0 - t0_2) / timescale
            relative_beta = impact_parameter_2 - impact_parameter
            center_t0 = (
                t0 + source_mass_ratio * t0_2
            ) * inverse_total_mass
            center_u0 = (
                impact_parameter
                + source_mass_ratio * impact_parameter_2
            ) * inverse_total_mass
            first_t0 = second_t0 = center_t0
            first_u0 = second_u0 = center_u0
            first_xi = (
                -source_mass_ratio * inverse_total_mass * relative_tau,
                -source_mass_ratio * inverse_total_mass * relative_beta,
            )
        elif source_orbit_coordinates in ("xallarap", "none"):
            first_t0 = second_t0 = t0
            first_u0 = second_u0 = impact_parameter
            first_xi = (xi_1, xi_2)
        else:
            raise ValueError(
                "source_orbit_coordinates must be 'xallarap' or "
                "'trajectory_offset'"
            )
        second_xi = (
            -first_xi[0] / source_mass_ratio,
            -first_xi[1] / source_mass_ratio,
        )

    def make_component(component_t0, component_u0, component_xi):
        xa_tau, xa_beta = xallarap_offsets(
            time,
            mode=xallarap_mode,
            xi_1=component_xi[0],
            xi_2=component_xi[1],
            reference_time=reference_time,
            **xallarap_parameters,
        )
        return binary_lens_trajectory(
            time,
            t0=component_t0,
            timescale=timescale,
            impact_parameter=component_u0,
            separation=separation,
            angle=angle,
            reference_time=reference_time,
            tau_offset=tau_offset + xa_tau,
            beta_offset=beta_offset + xa_beta,
            **lens_orbit_parameters,
        )

    return BinarySourceTrajectory(
        make_component(first_t0, first_u0, first_xi),
        make_component(second_t0, second_u0, second_xi),
    )


def binary_magnification_light_curve(
    time,
    mass_ratio,
    source_radius,
    limb_c=0.0,
    limb_d=0.0,
    *,
    trajectory_parameters,
    integration_parameters=None,
):
    """Evaluate one physical binary-lens light curve through the fused FFI."""

    from .trajectory import binary_magnification_trajectory

    geometry = binary_lens_trajectory(time, **trajectory_parameters)
    integration_parameters = (
        {} if integration_parameters is None else dict(integration_parameters)
    )
    magnification = binary_magnification_trajectory(
        geometry.source_x,
        geometry.source_y,
        geometry.separation,
        mass_ratio,
        source_radius,
        limb_c,
        limb_d,
        **integration_parameters,
    )
    return HigherOrderMagnificationResult(magnification, geometry)


def binary_source_magnification_light_curve(
    time,
    mass_ratio,
    source_radius_1,
    source_radius_2,
    flux_ratio,
    limb_c_1=0.0,
    limb_d_1=0.0,
    limb_c_2=0.0,
    limb_d_2=0.0,
    *,
    trajectory_parameters,
    integration_parameters=None,
):
    """Evaluate and flux-weight two native-compatible source trajectories."""

    from .trajectory import binary_magnification_trajectory

    geometry = binary_source_trajectories(time, **trajectory_parameters)
    integration_parameters = (
        {} if integration_parameters is None else dict(integration_parameters)
    )

    def evaluate(component, radius, limb_c, limb_d):
        result = binary_magnification_trajectory(
            component.source_x,
            component.source_y,
            component.separation,
            mass_ratio,
            radius,
            limb_c,
            limb_d,
            **integration_parameters,
        )
        return HigherOrderMagnificationResult(result, component)

    source1 = evaluate(geometry.source1, source_radius_1, limb_c_1, limb_d_1)
    source2 = evaluate(geometry.source2, source_radius_2, limb_c_2, limb_d_2)
    total = (
        source1.magnification.magnification
        + flux_ratio * source2.magnification.magnification
    ) / (1.0 + flux_ratio)
    return BinarySourceMagnificationResult(total, source1, source2, flux_ratio)


def _limited_ephemeris_indices(times, t_lim, reference_time):
    """Select contiguous interpolation windows before creating JAX arrays."""

    def absolute_time(value):
        return value + _RJD_ORIGIN if value < _RJD_ORIGIN else value

    lower, upper = (absolute_time(float(value)) for value in t_lim)
    windows = [(lower, upper)]
    if reference_time is not None:
        reference = absolute_time(float(reference_time))
        windows.append((reference, reference))
    selected = []
    for window_lower, window_upper in windows:
        if window_lower < times[0] or window_upper > times[-1]:
            raise ValueError(
                "Options.t_lim lies outside the available ephemeris table"
            )
        start = max(
            0,
            int(np.searchsorted(times, window_lower, side="right")) - 2,
        )
        stop = min(
            times.size,
            int(np.searchsorted(times, window_upper, side="left")) + 3,
        )
        selected.extend(range(start, stop))
    return np.unique(np.asarray(selected, dtype=np.int64))


def load_earth_ephemeris(path=None, *, t_lim=None, reference_time=None):
    """Load an optional interpolation-safe window of the Earth state table."""

    if path is None:
        # Traversable.joinpath accepted only one child argument on Python 3.9.
        resource = (
            resources.files("lcbinint_jax")
            .joinpath("data")
            .joinpath("earth_orbital_parallax_table.txt")
        )
        try:
            stream = resource.open(encoding="utf-8")
            description = "the bundled Earth ephemeris"
        except FileNotFoundError:
            # The source tree deliberately keeps data outside the Python
            # package. Retain that layout for editable/developer imports;
            # installed wheels use the resource above.
            source_path = Path(__file__).resolve().parents[2] / "data" / (
                "earth_orbital_parallax_table.txt"
            )
            stream = source_path.open(encoding="utf-8")
            description = str(source_path)
    else:
        source_path = Path(path)
        stream = source_path.open(encoding="utf-8")
        description = str(source_path)
    rows = []
    in_block = False
    with stream:
        for line in stream:
            stripped = line.strip()
            if not in_block:
                in_block = stripped.startswith("$$SOE")
                continue
            if stripped.startswith("$$EOE"):
                break
            fields = []
            for column, token in enumerate(stripped.split(",")):
                token = token.strip()
                if not token or column == 1:
                    continue
                try:
                    fields.append(float(token))
                except ValueError:
                    pass
            if len(fields) >= 7:
                rows.append(fields[:7])
    table = np.asarray(rows, dtype=np.float64)
    if table.ndim != 2 or table.shape[0] < 2:
        raise ValueError(f"no usable Earth ephemeris rows in {description}")
    if t_lim is not None:
        indices = _limited_ephemeris_indices(
            table[:, 0], t_lim, reference_time
        )
        table = table[indices]
    return EarthEphemeris(
        jnp.asarray(table[:, 0]),
        jnp.asarray(table[:, 1:4]),
        jnp.asarray(table[:, 4:7]),
    )
