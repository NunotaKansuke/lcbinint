#!/usr/bin/env python3
"""Plot a source-limb/image-limb correspondence for a binary lens.

The same source-limb angle ``phi`` controls the colour in both panels.  The
source-plane panel marks the part of the source limb that lies inside the
caustic with a thicker line.  Every image root of each source-limb point is
then plotted with the colour of that source point, so the fold-born image
limbs can be identified without assigning branches by eye.

The default parameters reproduce the geometry used in the accompanying
finite-source seed illustration:

    s=1, q=0.1, source=(-0.075, -0.05), rho=0.04

The implementation uses the real binary-lens equation and a fifth-degree
eliminated lens equation for the image roots.  It is deliberately independent
of the production integration path: this is a geometry diagnostic, not a
replacement for the finite-source magnifier.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.path import Path as PolygonPath
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D


TAU = 2.0 * np.pi
COLOUR_MAP = plt.get_cmap("jet")
INK = "#20262e"
INSIDE_COLOUR = "#d62728"
OUTSIDE_COLOUR = "#1f77b4"


def lens_parameters(separation: float, mass_ratio: float) -> tuple[float, ...]:
    if separation <= 0.0 or mass_ratio <= 0.0:
        raise ValueError("separation and mass_ratio must be positive")
    primary = 1.0 / (1.0 + mass_ratio)
    secondary = mass_ratio * primary
    return primary, secondary, -secondary * separation, primary * separation


def lens_map(z: np.ndarray | complex, parameters: tuple[float, ...]):
    primary, secondary, lens_one, lens_two = parameters
    with np.errstate(divide="ignore", invalid="ignore"):
        return (
            z
            - primary / (np.conjugate(z) - lens_one)
            - secondary / (np.conjugate(z) - lens_two)
        )


def jacobian_determinant(z: np.ndarray, parameters: tuple[float, ...]):
    primary, secondary, lens_one, lens_two = parameters
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        convergence = (
            primary / (z - lens_one) ** 2
            + secondary / (z - lens_two) ** 2
        )
        determinant = 1.0 - np.abs(convergence) ** 2
    return np.nan_to_num(determinant, nan=-1.0e12, posinf=-1.0e12, neginf=-1.0e12)


def critical_curve_segments(
    parameters: tuple[float, ...],
    *,
    grid_size: int,
    x_limits: tuple[float, float] = (-1.4, 1.5),
    y_limits: tuple[float, float] = (-1.4, 1.4),
) -> list[np.ndarray]:
    """Extract image-plane critical-curve segments from J=0."""

    x = np.linspace(*x_limits, grid_size)
    y = np.linspace(*y_limits, grid_size)
    xx, yy = np.meshgrid(x, y)
    values = jacobian_determinant(xx + 1.0j * yy, parameters)

    scratch, axis = plt.subplots()
    contour = axis.contour(xx, yy, values, levels=[0.0])
    segments = [segment for segment in contour.allsegs[0] if len(segment) >= 32]
    plt.close(scratch)
    return segments


def close_polygon(points: np.ndarray) -> np.ndarray:
    if np.linalg.norm(points[0] - points[-1]) > 1.0e-6:
        return np.vstack((points, points[0]))
    return points


def caustic_polygons(
    critical_segments: list[np.ndarray], parameters: tuple[float, ...]
) -> list[np.ndarray]:
    polygons = []
    for segment in critical_segments:
        critical = segment[:, 0] + 1.0j * segment[:, 1]
        caustic = lens_map(critical, parameters)
        polygon = np.column_stack((caustic.real, caustic.imag))
        polygons.append(close_polygon(polygon))
    return polygons


def inside_caustics(points: np.ndarray, polygons: list[np.ndarray]) -> np.ndarray:
    """Classify source-plane points by the mapped critical-curve polygons."""

    inside = np.zeros(len(points), dtype=bool)
    for polygon in polygons:
        path = PolygonPath(polygon, closed=True)
        inside |= path.contains_points(np.column_stack((points.real, points.imag)))
    return inside


def polynomial_add(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    length = max(len(first), len(second))
    result = np.zeros(length, dtype=complex)
    result[: len(first)] += first
    result[: len(second)] += second
    return result


def image_roots(
    source: complex, parameters: tuple[float, ...]
) -> list[complex]:
    """Return physical image roots of a binary lens for one source point.

    With ``w = conjugate(z)``, eliminating ``z`` from the lens equation gives
    a degree-five polynomial in ``w``.  The residual checks below remove the
    algebraic roots that do not satisfy the original real two-dimensional lens
    equation.
    """

    primary, secondary, lens_one, lens_two = parameters
    # A(w) = (w-lens_one)(w-lens_two), ascending coefficient order.
    polynomial_a = np.array(
        [lens_one * lens_two, -(lens_one + lens_two), 1.0], dtype=complex
    )
    polynomial_b = np.array(
        [-(primary * lens_two + secondary * lens_one), primary + secondary, 0.0],
        dtype=complex,
    )
    polynomial_c = source * polynomial_a + polynomial_b
    polynomial_d_one = polynomial_c - lens_one * polynomial_a
    polynomial_d_two = polynomial_c - lens_two * polynomial_a

    multiply = np.polynomial.polynomial.polymul
    polynomial = polynomial_add(
        multiply(
            np.array([-np.conjugate(source), 1.0], dtype=complex),
            multiply(polynomial_d_one, polynomial_d_two),
        ),
        -multiply(
            polynomial_a,
            primary * polynomial_d_two + secondary * polynomial_d_one,
        ),
    )

    roots = []
    for conjugate_root in np.roots(polynomial[::-1]):
        denominator = np.polynomial.polynomial.polyval(conjugate_root, polynomial_a)
        if abs(denominator) < 1.0e-9:
            continue
        numerator = np.polynomial.polynomial.polyval(conjugate_root, polynomial_c)
        root = numerator / denominator
        residual = abs(lens_map(root, parameters) - source)
        conjugacy_residual = abs(root - np.conjugate(conjugate_root))
        if residual > 3.0e-6 or conjugacy_residual > 3.0e-5:
            continue
        if all(abs(root - previous) > 3.0e-5 for previous in roots):
            roots.append(root)
    return sorted(roots, key=lambda value: (value.real, value.imag))


def source_limb_trace(
    centre: complex,
    radius: float,
    parameters: tuple[float, ...],
    caustics: list[np.ndarray],
    *,
    samples: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    angles = np.linspace(0.0, TAU, samples, endpoint=False)
    source_limb = centre + radius * np.exp(1.0j * angles)
    source_inside = inside_caustics(source_limb, caustics)

    image_points = []
    image_angles = []
    image_inside = []
    failed = 0
    for angle, source_point, is_inside in zip(
        angles, source_limb, source_inside, strict=True
    ):
        roots = image_roots(source_point, parameters)
        if not roots:
            failed += 1
        for root in roots:
            image_points.append(root)
            image_angles.append(angle)
            image_inside.append(is_inside)

    return (
        source_limb,
        source_inside,
        np.asarray(image_points, dtype=complex),
        np.asarray(image_angles, dtype=float),
        np.asarray(image_inside, dtype=bool),
        failed,
    )


def plot_figure(
    *,
    separation: float,
    mass_ratio: float,
    source_x: float,
    source_y: float,
    radius: float,
    limb_samples: int,
    contour_grid: int,
    output_stem: Path,
) -> dict[str, float | int]:
    parameters = lens_parameters(separation, mass_ratio)
    critical_segments = critical_curve_segments(
        parameters, grid_size=contour_grid
    )
    caustics = caustic_polygons(critical_segments, parameters)
    source_centre = complex(source_x, source_y)
    (
        source_limb,
        source_inside,
        image_points,
        image_angles,
        image_inside,
        failed,
    ) = source_limb_trace(
        source_centre,
        radius,
        parameters,
        caustics,
        samples=limb_samples,
    )

    centre_images = image_roots(source_centre, parameters)
    probe_source = source_centre + radius
    probe_images = image_roots(probe_source, parameters)

    figure, (source_axis, image_axis) = plt.subplots(
        1,
        2,
        figsize=(10.8, 6.2),
        gridspec_kw={"width_ratios": [1.15, 1.45]},
    )

    # Source plane: the caustic is the mapped critical curve.  The same
    # cyclic colour parameter used below is applied to every limb point.
    for caustic in caustics:
        source_axis.plot(caustic[:, 0], caustic[:, 1], color=INK, lw=1.25)
    angles = np.linspace(0.0, TAU, limb_samples, endpoint=False)
    source_axis.scatter(
        source_limb.real,
        source_limb.imag,
        c=angles,
        cmap=COLOUR_MAP,
        norm=Normalize(0.0, TAU),
        s=5.0,
        alpha=0.9,
        linewidths=0.0,
        rasterized=True,
        zorder=3,
    )
    source_inside = np.asarray(source_inside, dtype=bool)
    if np.any(source_inside):
        source_axis.scatter(
            source_limb[source_inside].real,
            source_limb[source_inside].imag,
            c=angles[source_inside],
            cmap=COLOUR_MAP,
            norm=Normalize(0.0, TAU),
            s=8.0,
            alpha=0.95,
            linewidths=0.0,
            rasterized=True,
            zorder=4,
        )
    source_axis.set_title("source plane")
    source_axis.set_xlabel(r"$u$ [$\theta_\mathrm{E}$]")
    source_axis.set_ylabel(r"$v$ [$\theta_\mathrm{E}$]")
    source_axis.set_aspect("equal")
    source_axis.set_xlim(-0.17, 0.02)
    source_axis.set_ylim(-0.145, 0.045)

    # Image plane: faint points show the full mapped source limb; thicker
    # points identify image-limb pieces sourced from inside the caustic.
    for critical in critical_segments:
        image_axis.plot(
            critical[:, 0],
            critical[:, 1],
            color=INK,
            lw=1.35,
            label="critical curve" if critical is critical_segments[0] else None,
            zorder=2,
        )
    image_axis.scatter(
        image_points.real,
        image_points.imag,
        c=image_angles,
        cmap=COLOUR_MAP,
        norm=Normalize(0.0, TAU),
        s=1.8,
        alpha=0.68,
        linewidths=0.0,
        rasterized=True,
        zorder=3,
    )
    if np.any(np.asarray(image_inside)):
        image_axis.scatter(
            image_points[np.asarray(image_inside)].real,
            image_points[np.asarray(image_inside)].imag,
            c=image_angles[np.asarray(image_inside)],
            cmap=COLOUR_MAP,
            norm=Normalize(0.0, TAU),
            s=3.8,
            alpha=0.93,
            linewidths=0.0,
            rasterized=True,
            zorder=4,
        )
    image_axis.set_title("image plane")
    image_axis.set_xlabel(r"$x$ [$\theta_\mathrm{E}$]")
    image_axis.set_ylabel(r"$y$ [$\theta_\mathrm{E}$]")
    image_axis.set_aspect("equal")
    image_axis.set_xlim(-1.10, 1.52)
    image_axis.set_ylim(-1.25, 1.25)

    scalar_mappable = ScalarMappable(norm=Normalize(0.0, TAU), cmap=COLOUR_MAP)
    scalar_mappable.set_array([])
    colour_bar = figure.colorbar(
        scalar_mappable,
        ax=(source_axis, image_axis),
        orientation="horizontal",
        fraction=0.045,
        pad=0.16,
        aspect=45,
    )
    colour_bar.set_label(
        r"same source-limb angle $\phi$ in both panels; thick limb = source inside caustic",
        labelpad=5,
    )
    colour_bar.set_ticks(np.linspace(0.0, TAU, 5))
    colour_bar.set_ticklabels(["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
    figure.subplots_adjust(left=0.08, right=0.98, top=0.91, bottom=0.27, wspace=0.27)

    output_stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_stem.with_suffix(".png"), dpi=240, bbox_inches="tight")
    figure.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)

    inside_fraction = float(np.mean(source_inside))
    image_count = len(image_points)
    return {
        "critical_segments": len(critical_segments),
        "source_inside_fraction": inside_fraction,
        "source_limb_samples": limb_samples,
        "image_limb_points": image_count,
        "centre_images": len(centre_images),
        "probe_images": len(probe_images),
        "failed_source_samples": failed,
    }


def plot_inside_outside_figure(
    *,
    separation: float,
    mass_ratio: float,
    source_x: float,
    source_y: float,
    radius: float,
    limb_samples: int,
    contour_grid: int,
    output_stem: Path,
) -> dict[str, float | int]:
    """Plot the same geometry with a binary inside/outside limb colour."""

    parameters = lens_parameters(separation, mass_ratio)
    critical_segments = critical_curve_segments(
        parameters, grid_size=contour_grid
    )
    caustics = caustic_polygons(critical_segments, parameters)
    source_centre = complex(source_x, source_y)
    (
        source_limb,
        source_inside,
        image_points,
        _,
        image_inside,
        failed,
    ) = source_limb_trace(
        source_centre,
        radius,
        parameters,
        caustics,
        samples=limb_samples,
    )

    centre_images = image_roots(source_centre, parameters)
    probe_source = source_centre + radius
    probe_images = image_roots(probe_source, parameters)

    figure, (source_axis, image_axis) = plt.subplots(
        1,
        2,
        figsize=(10.8, 6.2),
        gridspec_kw={"width_ratios": [1.15, 1.45]},
    )

    for caustic in caustics:
        source_axis.plot(caustic[:, 0], caustic[:, 1], color=INK, lw=1.25)
    source_inside = np.asarray(source_inside, dtype=bool)
    for is_inside, colour in (
        (False, OUTSIDE_COLOUR),
        (True, INSIDE_COLOUR),
    ):
        mask = source_inside == is_inside
        if np.any(mask):
            source_axis.scatter(
                source_limb[mask].real,
                source_limb[mask].imag,
                color=colour,
                s=6.0,
                alpha=0.9,
                linewidths=0.0,
                rasterized=True,
                zorder=3 if not is_inside else 4,
            )
    source_axis.legend(
        handles=[
            Line2D(
                [],
                [],
                color=INSIDE_COLOUR,
                lw=3.6,
                label="source inside caustic",
            ),
            Line2D(
                [],
                [],
                color=OUTSIDE_COLOUR,
                lw=3.2,
                label="source outside caustic",
            ),
        ],
        loc="lower left",
        frameon=False,
        fontsize=8.5,
    )
    source_axis.set_title("source plane")
    source_axis.set_xlabel(r"$u$ [$\theta_\mathrm{E}$]")
    source_axis.set_ylabel(r"$v$ [$\theta_\mathrm{E}$]")
    source_axis.set_aspect("equal")
    source_axis.set_xlim(-0.17, 0.02)
    source_axis.set_ylim(-0.145, 0.045)

    for critical in critical_segments:
        image_axis.plot(critical[:, 0], critical[:, 1], color=INK, lw=1.35)
    image_inside = np.asarray(image_inside, dtype=bool)
    for is_inside, colour in (
        (False, OUTSIDE_COLOUR),
        (True, INSIDE_COLOUR),
    ):
        mask = image_inside == is_inside
        if np.any(mask):
            image_axis.scatter(
                image_points[mask].real,
                image_points[mask].imag,
                color=colour,
                s=2.8,
                alpha=0.85,
                linewidths=0.0,
                rasterized=True,
                zorder=3 if not is_inside else 4,
            )
    image_axis.set_title("image plane")
    image_axis.set_xlabel(r"$x$ [$\theta_\mathrm{E}$]")
    image_axis.set_ylabel(r"$y$ [$\theta_\mathrm{E}$]")
    image_axis.set_aspect("equal")
    image_axis.set_xlim(-1.10, 1.52)
    image_axis.set_ylim(-1.25, 1.25)

    figure.subplots_adjust(
        left=0.08,
        right=0.98,
        top=0.91,
        bottom=0.15,
        wspace=0.27,
    )
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_stem.with_suffix(".png"), dpi=240, bbox_inches="tight")
    figure.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)

    return {
        "critical_segments": len(critical_segments),
        "source_inside_fraction": float(np.mean(source_inside)),
        "source_limb_samples": limb_samples,
        "image_limb_points": len(image_points),
        "centre_images": len(centre_images),
        "probe_images": len(probe_images),
        "failed_source_samples": failed,
    }


def parse_args() -> argparse.Namespace:
    repository = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--style",
        choices=("angle", "inside-outside"),
        default="angle",
        help="colour by source-limb angle or by caustic inside/outside status",
    )
    parser.add_argument("--s", type=float, default=1.0, dest="separation")
    parser.add_argument("--q", type=float, default=0.1, dest="mass_ratio")
    parser.add_argument("--xs", type=float, default=-0.075, dest="source_x")
    parser.add_argument("--ys", type=float, default=-0.05, dest="source_y")
    parser.add_argument("--rho", type=float, default=0.04, dest="radius")
    parser.add_argument("--limb-samples", type=int, default=2048)
    parser.add_argument("--contour-grid", type=int, default=850)
    parser.add_argument(
        "--output-stem",
        type=Path,
        default=None,
    )
    return parser.parse_args()


def main() -> None:
    arguments = parse_args()
    if arguments.limb_samples < 64 or arguments.contour_grid < 128:
        raise SystemExit("limb-samples must be >=64 and contour-grid must be >=128")
    if arguments.output_stem is None:
        default_name = (
            "source_image_limb_correspondence"
            if arguments.style == "angle"
            else "source_image_limb_inside_outside"
        )
        output_stem = Path(__file__).resolve().parents[1] / "figures" / default_name
    else:
        output_stem = arguments.output_stem

    plotter = (
        plot_figure
        if arguments.style == "angle"
        else plot_inside_outside_figure
    )
    diagnostics = plotter(
        separation=arguments.separation,
        mass_ratio=arguments.mass_ratio,
        source_x=arguments.source_x,
        source_y=arguments.source_y,
        radius=arguments.radius,
        limb_samples=arguments.limb_samples,
        contour_grid=arguments.contour_grid,
        output_stem=output_stem,
    )
    print(f"saved {output_stem.with_suffix('.png')}")
    print(f"saved {output_stem.with_suffix('.pdf')}")
    for key, value in diagnostics.items():
        print(f"{key}={value}")


if __name__ == "__main__":
    main()
