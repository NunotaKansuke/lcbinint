from dataclasses import dataclass, replace
import sys

import numpy as np

from . import algebraic_boundary

import os as _os
from pathlib import Path as _Path

# The native module otherwise reads the ephemeris from the build tree, which
# pip deletes after building a wheel. Point it at the installed copy.
_EPHEMERIS = _Path(__file__).with_name("data") / "earth_orbital_parallax_table.txt"
if _EPHEMERIS.is_file():
    _os.environ.setdefault("LCBININT_EARTH_EPHEMERIS", str(_EPHEMERIS))

from . import _lcbinint as _native
from ._lcbinint import *          # noqa: F401, F403
from ._lcbinint import obs
from . import image
from .image import ImagePlane
from .astrometry import AstrometryResult
from .warmup import WarmupReport as WarmupReport

_NativeOptions = _native.Options


def _normalize_t_lim(value):
    if value is None:
        return None
    try:
        values = tuple(value)
    except TypeError as error:
        raise TypeError("t_lim must be None or a two-element sequence") from error
    if len(values) != 2:
        raise ValueError("t_lim must contain exactly two time limits")
    try:
        lower, upper = (float(item) for item in values)
    except (TypeError, ValueError) as error:
        raise TypeError("t_lim values must be real numbers") from error
    import math

    if not math.isfinite(lower) or not math.isfinite(upper):
        raise ValueError("t_lim values must be finite")
    if not lower < upper:
        raise ValueError("t_lim must satisfy lower < upper")
    return (lower, upper)


def _normalize_finite_source_backend(value):
    if value is None:
        return None
    if not isinstance(value, str) or value not in ("default", "algebraic_boundary"):
        raise ValueError(
            "finite_source_backend must be None, 'default', or 'algebraic_boundary'"
        )
    return value


def _normalize_binary_integration_chart(value):
    if value is not None and (not isinstance(value, str) or value not in ("radial", "angular")):
        raise ValueError("binary_integration_chart must be None, 'angular', or 'radial'")
    return value


def _default_finite_source_backend(native_curve, *, jax=False):
    """Select the backend supported by the model."""
    model = native_curve.model
    if (
        model.lens in ("binary", "triple")
        and (model.lens != "triple" or (not jax and not model.parallax
             and native_curve.orbital_motion == "static" and native_curve.ld_d == 0.0))
        and model.source == "single"
        and (model.xallarap == "none" or (
            model.lens == "binary" and model.finite_source and native_curve.ld_d == 0.
            and native_curve.options.param_type in ("vbm", "vbm_center_of_mass")
        ))
    ):
        return "algebraic_boundary"
    return "default"


def _ephemeris_t_lim(t_lim):
    if t_lim is None:
        return None
    return tuple(
        value + 2450000.0 if value < 2450000.0 else value
        for value in t_lim
    )


class Options:
    """Public numerical options plus Python-only execution controls.

    ``jax`` and ``t_lim`` deliberately live outside ``lcbi_options`` so these
    controls do not change the layout of the public C ABI structure.
    ``finite_source_backend=None`` selects the backend after the model
    is known: single-source binary and supported native static triple curves
    use algebraic boundary, while models outside that backend's support keep the standard router. Pass
    ``'default'`` explicitly to request the legacy router for either lens.
    `binary_integration_chart` selects radial or fixed-angle integration for
    native single-source binary algebraic curves in COM or VBM coordinates.
    Both values and gradients default to fixed-angle integration for these curves.
    """

    __slots__ = (
        "_native", "_jax", "_t_lim", "_t_lim_locked",
        "_finite_source_backend", "_binary_integration_chart",
    )

    def __init__(
        self, *args, jax=False, t_lim=None, finite_source_backend=None,
        binary_integration_chart=None, **kwargs,
    ):
        self._native = _NativeOptions(*args, **kwargs)
        self._jax = bool(jax)
        self._t_lim = _normalize_t_lim(t_lim)
        self._t_lim_locked = False
        self._finite_source_backend = _normalize_finite_source_backend(
            finite_source_backend
        )
        self.binary_integration_chart = binary_integration_chart

    @classmethod
    def _from_native(
        cls, native, *, jax=False, t_lim=None, finite_source_backend=None,
        binary_integration_chart=None,
    ):
        result = cls.__new__(cls)
        object.__setattr__(result, "_native", native)
        object.__setattr__(result, "_jax", bool(jax))
        object.__setattr__(result, "_t_lim", _normalize_t_lim(t_lim))
        object.__setattr__(result, "_t_lim_locked", True)
        object.__setattr__(
            result,
            "_finite_source_backend",
            _normalize_finite_source_backend(finite_source_backend),
        )
        result.binary_integration_chart = binary_integration_chart
        return result

    @property
    def binary_integration_chart(self):
        return self._binary_integration_chart

    @property
    def jax(self):
        return self._jax

    @property
    def t_lim(self):
        return self._t_lim

    @property
    def finite_source_backend(self):
        return self._finite_source_backend

    def __getattr__(self, name):
        native = object.__getattribute__(self, "_native")
        return getattr(native, name)

    def __setattr__(self, name, value):
        if name == "jax":
            object.__setattr__(self, "_jax", bool(value))
        elif name == "t_lim":
            if getattr(self, "_t_lim_locked", False):
                raise AttributeError(
                    "LightCurve.options.t_lim is fixed at construction"
                )
            object.__setattr__(self, "_t_lim", _normalize_t_lim(value))
        elif name == "finite_source_backend":
            object.__setattr__(
                self, "_finite_source_backend",
                _normalize_finite_source_backend(value),
            )
        elif name == "binary_integration_chart":
            object.__setattr__(self, "_binary_integration_chart", _normalize_binary_integration_chart(value))
        elif name in self.__slots__:
            object.__setattr__(self, name, value)
        else:
            setattr(self._native, name, value)

    def __repr__(self):
        try:
            native = repr(object.__getattribute__(self, "_native"))
        except AttributeError:
            return "<lc.Options (uninitialized)>"
        rendered = native.replace(
            "<lc.Options ",
            f"<lc.Options backend='{'jax' if self.jax else 'native'}' ",
            1,
        )
        if self.finite_source_backend not in (None, "default"):
            rendered = rendered[:-1] + (
                f" finite_source_backend={self.finite_source_backend!r}>"
            )
        if self.binary_integration_chart is not None:
            rendered = rendered[:-1] + f" binary_integration_chart={self.binary_integration_chart!r}>"
        if self.t_lim is not None:
            rendered = rendered[:-1] + f" t_lim={self.t_lim}>"
        return rendered


Parameters = _native.Parameters
# Compatibility name for the parameter container. Unlike the removed
# function-style evaluators, this does not create an alternate evaluation API.
LensParams = _native.Parameters
LimbDarkening = _native.LimbDarkening
_NativeLightCurve = _native.LightCurve
_NativeLightCurveInfo = _native.LightCurveInfo
SourceTrajectory = _native.SourceTrajectory
BinarySourceComponent = _native.BinarySourceComponent
BinarySourceComponents = _native.BinarySourceComponents
GeometryBranches = _native.GeometryBranches
Model = _native.Model
OrbitalMotionMode = _native.OrbitalMotionMode
XallarapParamType = _native.XallarapParamType
_binary_images = _native._binary_images
_binary_safety_diagnostic = _native._binary_safety_diagnostic
_native_binary_ray_shooting = _native.binary_ray_shooting


@dataclass(frozen=True)
class LightCurveInfo:
    """One light-curve result, with optional gradients and per-epoch status.

    ``magnifications`` is the best finite estimate available for each epoch.
    If finite-source support cannot be established before an integral estimate
    exists, the point-source value is returned and diagnostics mark that
    fallback. ``status`` uses 0 for accepted values, 1 for unconverged estimates,
    and 2 when image support could not be established. With
    ``with_gradient=True``, ``gradient_valid`` reports whether each candidate
    passed the backend's reliability checks.
    ``gradients`` always contains the computed candidate for each requested
    epoch, including best-effort finite-difference candidates when the analytic
    pass cannot produce a finite row on other backends. Algebraic-boundary
    calls retain finite candidates regardless of diagnostic flags and raise
    an error if no finite value or derivative candidate exists. They never
    return NaN-filled numerical results. ``gradient_valid`` is diagnostic and
    never replaces a candidate with zero or ``None``. Detailed backend
    diagnostics are included only when requested with ``with_diagnostics=True``.
    Supported eager binary calls use the algebraic-boundary value path
    and its forward-mode Jacobian. `gradient_valid` records whether the analytic derivative pass produced
    usable output under its route's support and continuation checks.

    The object converts to its magnification array for NumPy/JAX expressions,
    while retaining status and gradient metadata for callers that need it.
    """

    OK = 0
    UNCONVERGED = 1
    SUPPORT_UNPROVEN = 2
    COVERAGE_UNCERTIFIED = 3

    times: object
    magnifications: object
    status: object
    gradients: object = None
    gradient_valid: object = None
    gradient_parameters: tuple = ()
    value_converged: object = None
    support_certified: object = None
    diagnostics: object = None
    seed_support_proven: object = None
    frontier_discovery_completed: object = None
    support_required: object = None

    __array_priority__ = 1000

    @classmethod
    def _from_native_fields(cls, times, fields):
        # The compact binding returns a new dictionary with checked arrays on
        # each call. Transfer it directly into the frozen dataclass instance.
        fields["times"] = times
        fields["diagnostics"] = None
        fields.setdefault("gradients", None)
        fields.setdefault("gradient_valid", None)
        fields.setdefault("gradient_parameters", ())
        result = object.__new__(cls)
        object.__setattr__(result, "__dict__", fields)
        return result

    @property
    def statuses(self):
        """Human-readable per-epoch status names."""
        return self.status_names

    @property
    def status_codes(self):
        return self.status

    @property
    def finite_source_converged(self):
        return self.value_converged

    @property
    def finite_source_magnifications(self):
        """Alias for the estimate in ``magnifications``.

        The algebraic-boundary backend retains its integral candidate when
        coverage is uncertified. Other backends may return a fallback;
        inspect ``status`` and ``diagnostics`` before using the estimate.
        """
        return self.magnifications

    @property
    def all_converged(self):
        import numpy as np

        return bool(np.all(np.asarray(self.status) == self.OK))

    @property
    def all_values_converged(self):
        """Whether every value met its integration budget, independently of coverage."""
        import numpy as np

        return self.value_converged is not None and bool(
            np.all(np.asarray(self.value_converged))
        )

    @property
    def unconverged_indices(self):
        import numpy as np

        return np.flatnonzero(np.asarray(self.status) != self.OK).tolist()

    @property
    def status_names(self):
        import numpy as np

        names = {
            self.OK: "ok",
            self.UNCONVERGED: "unconverged",
            self.SUPPORT_UNPROVEN: "support_unproven",
            self.COVERAGE_UNCERTIFIED: "coverage_uncertified",
        }
        return np.asarray(
            [names.get(int(code), "unconverged") for code in np.asarray(self.status).reshape(-1)],
            dtype=object,
        ).reshape(np.shape(self.status))

    @property
    def shape(self):
        return self.magnifications.shape

    @property
    def ndim(self):
        return self.magnifications.ndim

    @property
    def dtype(self):
        return self.magnifications.dtype

    def __array__(self, dtype=None, copy=None):
        import numpy as np

        values = np.asarray(self.magnifications, dtype=dtype)
        return values.copy() if copy else values

    def __jax_array__(self):
        import jax.numpy as jnp

        return jnp.asarray(self.magnifications)

    def __getitem__(self, key):
        return self.magnifications[key]

    def __len__(self):
        return len(self.magnifications)

    def __iter__(self):
        return iter(self.magnifications)

    def __getattr__(self, name):
        diagnostics = object.__getattribute__(self, "diagnostics")
        if diagnostics is not None:
            if isinstance(diagnostics, dict) and name in diagnostics:
                return diagnostics[name]
            if isinstance(diagnostics, dict):
                aliases = {
                    "finite_source_error_estimates": "error_estimate",
                    "finite_source_converged": "value_converged",
                    "finite_source_method_names": "finite_source_method_name",
                }
                key = aliases.get(name)
                if key in diagnostics:
                    return diagnostics[key]
            if hasattr(diagnostics, name):
                return getattr(diagnostics, name)
        values = object.__getattribute__(self, "magnifications")
        if hasattr(values, name):
            return getattr(values, name)
        raise AttributeError(name)

    def __sub__(self, other):
        return self.magnifications - other

    def __rsub__(self, other):
        return other - self.magnifications

    def __add__(self, other):
        return self.magnifications + other

    def __radd__(self, other):
        return other + self.magnifications

    def __mul__(self, other):
        return self.magnifications * other

    def __rmul__(self, other):
        return other * self.magnifications

    def __truediv__(self, other):
        return self.magnifications / other

    def __neg__(self):
        return -self.magnifications

    def tree_flatten(self):
        children = (
            self.times,
            self.magnifications,
            self.status,
            self.gradients,
            self.gradient_valid,
            self.value_converged,
            self.support_certified,
            self.seed_support_proven,
            self.frontier_discovery_completed,
            self.support_required,
        )
        return children, self.gradient_parameters

    @classmethod
    def tree_unflatten(cls, gradient_parameters, children):
        (times, magnifications, status, gradients, gradient_valid, converged,
         support, seeds, discovery, required) = children
        return cls(
            times=times,
            magnifications=magnifications,
            status=status,
            gradients=gradients,
            gradient_valid=gradient_valid,
            gradient_parameters=gradient_parameters,
            value_converged=converged,
            support_certified=support,
            seed_support_proven=seeds,
            frontier_discovery_completed=discovery,
            support_required=required,
        )


_lightcurve_info_jax_registered = False


def _register_lightcurve_info_pytree():
    global _lightcurve_info_jax_registered
    if _lightcurve_info_jax_registered:
        return
    import jax

    try:
        jax.tree_util.register_pytree_node_class(LightCurveInfo)
    except ValueError:
        pass
    _lightcurve_info_jax_registered = True

_PARAMETER_FIELDS = {
    "t0": "t0", "tE": "tE", "u0": "u0", "alpha": "alpha",
    "s": "s", "q": "q", "rho": "rho", "q2": "q2", "sep2": "sep2",
    "ang": "ang", "piEN": "piEN", "piEE": "piEE", "ra": "ra",
    "dec": "dec", "tfix": "tfix", "obs_lat": "obs_lat", "obs_lon": "obs_lon",
    "orbital_motion_mode": "orbital_motion_mode", "g1": "g1", "g2": "g2",
    "g3": "g3", "lom_szs": "lom_szs", "lom_ar": "lom_ar", "v_sep": "v_sep",
    "xi_1": "xi_1", "xi_2": "xi_2", "omega_xa": "omega_xa",
    "inc_xa": "inc_xa", "phi_xa": "phi_xa",
    "limb_darkening_c": "limb_darkening_c",
    "limb_darkening_d": "limb_darkening_d",
}


def _warmup_value_fingerprint(value):
    def scalar(item):
        if isinstance(item, float):
            import math

            if math.isnan(item):
                return ("float", "nan")
            if math.isinf(item):
                return ("float", "+inf" if item > 0.0 else "-inf")
        return item

    try:
        import numpy as np

        array = np.asarray(value)
        if array.ndim == 0:
            return scalar(array.item())
        return (
            str(array.dtype),
            tuple(array.shape),
            tuple(scalar(item) for item in array.ravel().tolist()),
        )
    except Exception:
        return repr(value)


def _warmup_parameter_fingerprint(values):
    return tuple(
        sorted((str(key), _warmup_value_fingerprint(value))
               for key, value in values.items())
    )

if not hasattr(LimbDarkening, "quadratic"):
    LimbDarkening.quadratic = staticmethod(lambda c, d: LimbDarkening(c, d))


class LightCurve:
    def __init__(self, *args, orbital_motion_mode=None, **kwargs):
        if orbital_motion_mode is not None:
            kwargs["orbital_motion"] = _orbital_motion_name(orbital_motion_mode)
        jax_argument = kwargs.pop("jax", None)
        jax = bool(jax_argument) if jax_argument is not None else False
        finite_source_backend = None
        binary_integration_chart = None
        t_lim = None
        positional = list(args)
        if positional and isinstance(positional[0], Options):
            options = positional[0]
            positional[0] = options._native
            t_lim = options.t_lim
            finite_source_backend = options.finite_source_backend
            binary_integration_chart = options.binary_integration_chart
            if jax_argument is None:
                jax = options.jax
        elif isinstance(kwargs.get("options"), Options):
            options = kwargs["options"]
            kwargs["options"] = options._native
            t_lim = options.t_lim
            finite_source_backend = options.finite_source_backend
            binary_integration_chart = options.binary_integration_chart
            if jax_argument is None:
                jax = options.jax
        if t_lim is not None:
            site = None
            if len(positional) >= 4:
                site = positional[3]
            elif "site" in kwargs:
                site = kwargs["site"]
            if (
                site is not None
                and getattr(site, "kind", None) == "space"
                and site.has_position
            ):
                lower, upper = _ephemeris_t_lim(t_lim)
                limited_site = site._limited_to(lower, upper)
                if len(positional) >= 4:
                    positional[3] = limited_site
                else:
                    kwargs["site"] = limited_site
        self._native = _NativeLightCurve(*positional, **kwargs)
        self._compact_algebraic = self._native._compact_algebraic_boundary
        # Existing xallarap batch and fused-likelihood calls still use the
        # standard router. Only the single-curve solver has a fused Jacobian.
        self._implicit_xallarap = (
            finite_source_backend is None and binary_integration_chart is None
            and self._native.model.xallarap != "none"
        )
        if finite_source_backend is None:
            finite_source_backend = _default_finite_source_backend(self._native, jax=jax)
        self.limb_darkening = LimbDarkening(self._native.ld_c, self._native.ld_d)
        self._options = Options._from_native(
            self._native.options,
            jax=jax,
            t_lim=t_lim,
            finite_source_backend=finite_source_backend,
            binary_integration_chart=binary_integration_chart,
        )
        self._validate_backend_combination()
        self._warmup_uses_standard_router = False
        self.clear_warmup()
        self.lens = self._native.lens
        if jax and self._native.model.parallax:
            # Materialize the ephemeris outside any later JAX trace.
            from .jax_backend import _earth_ephemeris

            _earth_ephemeris(t_lim, self._native.t_ref)

    @property
    def options(self):
        return self._options

    @property
    def parallax(self):
        return bool(self._native.model.parallax)

    def _merge_params(self, params=None, **kwargs):
        if params is None:
            return dict(kwargs)
        elif isinstance(params, dict):
            if not kwargs:
                return params
            merged = dict(params)
        elif isinstance(params, Parameters):
            merged = {
                key: getattr(params, attribute)
                for key, attribute in _PARAMETER_FIELDS.items()
            }
        else:
            raise TypeError("params must be a dict, Parameters, or None")
        merged.update(kwargs)
        return merged

    def _validate_time_limit(self, times):
        if not self.parallax or self._options.t_lim is None or times is None:
            return
        try:
            import numpy as np

            concrete = np.asarray(times)
        except Exception:
            # A traced JAX time is checked with a device-side mask.
            return
        lower, upper = self._options.t_lim
        if not np.all(np.isfinite(concrete)):
            raise ValueError("times must be finite")
        if np.any(concrete < lower) or np.any(concrete > upper):
            raise ValueError(
                f"times must lie within Options.t_lim=[{lower}, {upper}]"
            )

    def _warmup_configuration_fingerprint(self):
        options = self._options
        model = self._native.model
        sky = model.sky
        sky_fingerprint = None if sky is None else (
            float(sky.ra_deg),
            float(sky.dec_deg),
        )
        return (
            model.lens,
            model.source,
            bool(model.finite_source),
            float(self._native.ld_c),
            float(self._native.ld_d),
            options.param_type,
            options.inverse_ray_grid,
            int(options.caustic_bins),
            float(options.grid_ratio),
            options.polar_source_bins,
            options.polar_grid_ratio,
            int(options.max_source_bins),
            float(options.finite_source_tol),
            float(options.finite_source_reltol),
            float(options.point_source_threshold),
            float(options.hexadecapole_threshold),
            float(options.adaptive_hex_threshold),
            bool(options.jax),
            options.finite_source_backend,
            options.binary_integration_chart,
            model.orbital_motion,
            model.xallarap,
            model.source_orbit_coordinates,
            bool(model.parallax),
            bool(model.terrestrial),
            sky_fingerprint,
            model.t_ref,
        )

    @property
    def warmup_profile(self):
        return self._warmup_profile

    @property
    def warmup_plan(self):
        return self._warmup_profile

    def clear_warmup(self):
        if self._warmup_uses_standard_router:
            self._options.finite_source_backend = "algebraic_boundary"
            self._warmup_uses_standard_router = False
        self._warmup_profile = None
        self._warmup_methods = None
        self._warmup_jax_function = None
        self._warmup_drift_warned = False

    def warmup(self, times, params=None, **kwargs):
        """Prepare the selected backend for repeated evaluation.

        Both backends retain a baseline-anchored per-epoch plan for reuse
        across nearby parameter proposals. Native execution keeps its C++ plan;
        JAX compiles a grouped fixed-route/``nbin`` callable and executes it
        once during warm-up. No magnification values are memoized, so JAX
        gradients remain connected to the current parameters. For automatic
        ``nbin``, JAX takes the initial route/bin proposal from its own
        dispatcher; the native calibration remains the numerical reference,
        and a generic certification/refinement pass is run if the two
        discretisations do not yet agree.
        """
        self._validate_backend_combination()
        if self._warmup_uses_standard_router:
            self.clear_warmup()
        if self._options.finite_source_backend != "algebraic_boundary":
            return self._prepare_warmup(times, params, **kwargs)
        if not self._implicit_xallarap:
            raise NotImplementedError(
                "warmup is not implemented for finite_source_backend='algebraic_boundary'"
            )
        # A calibration request explicitly needs the standard router. Keep
        # the plan and all subsequent evaluations on that same backend.
        self._options.finite_source_backend = "default"
        try:
            report = self._prepare_warmup(times, params, **kwargs)
        except Exception:
            self._options.finite_source_backend = "algebraic_boundary"
            raise
        self._warmup_uses_standard_router = True
        return report

    def _prepare_warmup(self, times, params, **kwargs):
        grid_timing_repeats = kwargs.pop("grid_timing_repeats", 1)
        self._validate_time_limit(times)
        merged = self._merge_params(params, **kwargs)
        parameter_fingerprint = _warmup_parameter_fingerprint(merged)
        configuration_fingerprint = self._warmup_configuration_fingerprint()
        # A failed replacement warmup must not leave an older proposal
        # neighbourhood active under the caller's feet.
        self.clear_warmup()
        if self._options.jax:
            from .warmup import build_jax_warmup_report

            report = build_jax_warmup_report(
                self,
                times,
                merged,
                parameter_fingerprint=parameter_fingerprint,
                configuration_fingerprint=configuration_fingerprint,
                grid_timing_repeats=grid_timing_repeats,
            )
            import numpy as np
            from .warmup import METHOD_NAMES

            self._warmup_profile = report
            self._warmup_methods = np.asarray(
                [METHOD_NAMES.index(method) for method in report.methods],
                dtype=np.int64,
            )
            self._warmup_jax_function = report.execution_plan
            self._warmup_drift_warned = False
            return report
        from .warmup import build_warmup_report

        report, methods = build_warmup_report(
            self,
            times,
            merged,
            parameter_fingerprint=parameter_fingerprint,
            configuration_fingerprint=configuration_fingerprint,
            grid_timing_repeats=grid_timing_repeats,
        )
        if not report.all_calibrated:
            raise RuntimeError(
                "warmup could not calibrate every epoch; no partial plan was retained"
            )
        self._warmup_profile = report
        self._warmup_methods = methods
        self._warmup_drift_warned = False
        return report

    def _matching_warmup(self, times, merged):
        profile = self._warmup_profile
        if profile is None or self._warmup_methods is None:
            return False
        try:
            import numpy as np

            concrete_times = np.asarray(times, dtype=float)
            if concrete_times.ndim == 0:
                concrete_times = concrete_times.reshape(1)
            return (
                np.array_equal(concrete_times, profile.times)
                and self._warmup_configuration_fingerprint()
                == profile.configuration_fingerprint
            )
        except Exception:
            return False

    def warmup_drift(self, times, params=None, **kwargs):
        """Compare concrete proposal geometry with the retained warmup plan."""
        from .warmup import compare_warmup_geometry

        merged = self._merge_params(params, **kwargs)
        profile = self._warmup_profile
        geometry = None if profile is None else profile.geometry
        return compare_warmup_geometry(self, times, merged, geometry)

    def _warn_if_warmup_drift(self, times, merged):
        report = self.warmup_drift(times, merged)
        if not report.warn:
            self._warmup_drift_warned = False
            return report
        if not self._warmup_drift_warned:
            import warnings

            warnings.warn(
                "warmup geometry has moved outside its calibrated neighbourhood: "
                + "; ".join(report.reasons)
                + ". The retained epoch methods/resolutions are still being used.",
                RuntimeWarning,
                stacklevel=3,
            )
            self._warmup_drift_warned = True
        return report

    def _validate_backend_combination(self):
        if self._options.binary_integration_chart is not None:
            model = self._native.model
            if (self._options.jax or self._options.finite_source_backend != "algebraic_boundary"
                    or model.lens != "binary" or model.source != "single"
                    or self._options.coordinates not in ("vbm", "center_of_mass", "vbm_center_of_mass")):
                raise ValueError("binary_integration_chart requires the native algebraic_boundary backend "
                                 "with a single-source binary lens in COM/VBM coordinates")
        if self._options.finite_source_backend != "algebraic_boundary":
            return
        model = self._native.model
        if model.lens not in ("binary", "triple") or model.source != "single":
            raise ValueError(
                "finite_source_backend='algebraic_boundary' requires a single-source binary or triple lens"
            )
        if model.xallarap != "none" and (
            model.lens != "binary" or self._options.param_type not in ("vbm", "vbm_center_of_mass")
        ):
            raise ValueError(
                "algebraic-boundary xallarap requires a VBM binary lens"
            )

    def _evaluate_values(
        self, times, merged, *, with_gradient=False, with_diagnostics=True
    ):
        """Build the common value/status record for every public call mode."""

        if self._options.t_lim is not None:
            self._validate_time_limit(times)

        # A tracer cannot exist before JAX has been imported. Native calls
        # must not pay JAX import/initialization costs just to test their inputs.
        jax_module = sys.modules.get("jax")

        def contains_tracer(value, tracer_type):
            if isinstance(value, tracer_type):
                return True
            if isinstance(value, dict):
                value = value.values()
            elif not isinstance(value, (tuple, list)):
                return False
            return any(contains_tracer(item, tracer_type) for item in value)

        traced = False
        if jax_module is not None:
            tracer_type = jax_module.core.Tracer
            traced = contains_tracer(times, tracer_type) or any(
                contains_tracer(v, tracer_type) for v in merged.values()
                if not isinstance(v, (float, int))
            )
        if traced:
            self._validate_backend_combination()
            if self._options.binary_integration_chart is not None:
                raise ValueError("binary_integration_chart requires native evaluation with concrete inputs")
            if (self._options.finite_source_backend == "algebraic_boundary"
                    and self._native.model.lens == "triple"):
                raise ValueError(
                    "native triple algebraic gradients use with_gradient=True; JAX tracing is unsupported"
                )
            _register_lightcurve_info_pytree()
            import jax.numpy as jnp
            from .jax_backend import magnification

            time_array = jnp.asarray(times)
            if time_array.ndim == 0:
                time_array = jnp.reshape(time_array, (1,))
            elif time_array.ndim != 1:
                raise ValueError("times must be a scalar or one-dimensional array")
            if (
                self._options.finite_source_backend != "algebraic_boundary"
                and self._native.lens == "binary"
                and self._native.model.source == "single"
            ):
                from .jax_backend import info as jax_info

                raw = jax_info(
                    self._native, self._options, time_array, merged
                )
                primary = jnp.ravel(raw.magnifications)
                finite_source = jnp.ravel(raw.finite_source_magnifications)
                point_source = jnp.ravel(raw.point_source_magnifications)
                estimates = jnp.full_like(primary, 1.0)
                for candidate in (point_source, finite_source, primary):
                    estimates = jnp.where(
                        jnp.isfinite(candidate), candidate, estimates
                    )
                converged = jnp.ravel(raw.finite_source_converged)
                converged = converged & jnp.isfinite(primary)
                support = jnp.ravel(raw.support_certified)
                status = jnp.where(
                    converged,
                    LightCurveInfo.OK,
                    jnp.where(
                        support,
                        LightCurveInfo.UNCONVERGED,
                        LightCurveInfo.SUPPORT_UNPROVEN,
                    ),
                ).astype(jnp.int8)
                return LightCurveInfo(
                    times=time_array,
                    magnifications=estimates,
                    status=status,
                    value_converged=converged,
                    support_certified=support,
                    diagnostics=raw,
                )
            if self._options.finite_source_backend == "algebraic_boundary":
                from .jax_backend import algebraic_boundary_info

                raw = algebraic_boundary_info(
                    self._native, self._options, time_array, merged
                )
                estimates = raw.magnification
                status = jnp.where(
                    ~raw.value_converged,
                    LightCurveInfo.UNCONVERGED,
                    jnp.where(
                        raw.support_required & ~raw.support_certified,
                        LightCurveInfo.SUPPORT_UNPROVEN,
                        LightCurveInfo.OK,
                    ),
                ).astype(jnp.int8)
                return LightCurveInfo(
                    times=time_array,
                    magnifications=estimates,
                    status=status,
                    value_converged=raw.value_converged,
                    support_certified=raw.support_certified,
                    support_required=raw.support_required,
                    diagnostics=raw,
                )
            values = magnification(
                self._native,
                self._options,
                time_array,
                merged,
                finite_source_backend=self._options.finite_source_backend,
            )
            finite = jnp.isfinite(values)
            estimates = jnp.where(finite, values, 1.0)
            status = jnp.where(
                finite,
                LightCurveInfo.OK,
                LightCurveInfo.UNCONVERGED,
            ).astype(jnp.int8)
            return LightCurveInfo(
                times=time_array,
                magnifications=estimates,
                status=status,
                value_converged=finite,
            )

        time_array = np.asarray(times, dtype=float)
        if time_array.ndim == 0:
            time_array = time_array.reshape(1)
        elif time_array.ndim != 1:
            raise ValueError("times must be a scalar or one-dimensional array")

        compact = (
            not with_diagnostics and self._options.finite_source_backend == "algebraic_boundary"
            and not (self._options.jax and self._options.binary_integration_chart is not None)
            and (not with_gradient or (self._native.orbital_motion == "static" and not self.parallax))
        )
        if not compact:
            self._validate_backend_combination()

        if (
            self._options.jax
            and self._options.finite_source_backend != "algebraic_boundary"
            and self._matching_warmup(time_array, merged)
            and self._warmup_jax_function is not None
        ):
            self._warn_if_warmup_drift(time_array, merged)
            import jax.numpy as jnp

            values = jnp.ravel(self._warmup_jax_function(time_array, merged))
            finite = jnp.isfinite(values)
            return LightCurveInfo(
                times=time_array,
                magnifications=jnp.where(finite, values, 1.0),
                status=jnp.where(
                    finite, LightCurveInfo.OK,
                    LightCurveInfo.UNCONVERGED,
                ).astype(jnp.int8),
                value_converged=finite,
            )

        if (
            self._options.jax
            and self._options.finite_source_backend != "algebraic_boundary"
        ):
            _register_lightcurve_info_pytree()
            import jax.numpy as jnp
            from .jax_backend import info as jax_info, magnification

            if self._native.lens == "binary" and self._native.model.source == "single":
                raw = jax_info(
                    self._native, self._options, time_array, merged
                )
                primary = jnp.ravel(raw.magnifications)
                finite_source = jnp.ravel(raw.finite_source_magnifications)
                point_source = jnp.ravel(raw.point_source_magnifications)
                values = jnp.full_like(primary, 1.0)
                for candidate in (point_source, finite_source, primary):
                    values = jnp.where(
                        jnp.isfinite(candidate), candidate, values
                    )
                converged = jnp.ravel(raw.finite_source_converged)
                converged = converged & jnp.isfinite(primary)
                support = jnp.ravel(raw.support_certified)
                status = jnp.where(
                    converged,
                    LightCurveInfo.OK,
                    jnp.where(
                        support,
                        LightCurveInfo.UNCONVERGED,
                        LightCurveInfo.SUPPORT_UNPROVEN,
                    ),
                ).astype(jnp.int8)
                return LightCurveInfo(
                    times=jnp.asarray(time_array),
                    magnifications=values,
                    status=status,
                    value_converged=converged,
                    support_certified=support,
                    diagnostics=raw,
                )

            values = jnp.ravel(magnification(
                self._native,
                self._options,
                time_array,
                merged,
                finite_source_backend="default",
            ))
            finite = jnp.isfinite(values)
            return LightCurveInfo(
                times=jnp.asarray(time_array),
                magnifications=jnp.where(finite, values, 1.0),
                status=jnp.where(
                    finite, LightCurveInfo.OK,
                    LightCurveInfo.UNCONVERGED,
                ).astype(jnp.int8),
                value_converged=finite,
            )

        if self._options.finite_source_backend == "algebraic_boundary":
            raw = algebraic_boundary.lightcurve_value(
                self, time_array, merged, with_gradient=with_gradient,
                with_diagnostics=with_diagnostics, _info_fields=compact,
            )
            if "magnifications" in raw:
                return LightCurveInfo._from_native_fields(time_array, raw)
            values = np.asarray(raw["mu"], dtype=float).reshape(-1)
            converged = np.asarray(raw["fully_converged"], dtype=bool).reshape(-1)
            # lightcurve_value has already checked every magnification.
            support = np.asarray(raw["support_certified"], dtype=bool).reshape(-1)
            integrated = np.asarray(raw["integrator_used"], dtype=bool).reshape(-1)
            value_converged = np.asarray(raw["value_converged"], dtype=bool).reshape(-1)
            seeds = np.asarray(raw["seed_support_proven"], dtype=bool).reshape(-1)
            discovery = np.asarray(raw["frontier_discovery_completed"], dtype=bool).reshape(-1)
            if with_diagnostics:
                raw["value_fallback_kind"] = raw["value_fallback_kind"].astype(str)
            status = np.where(
                ~value_converged,
                LightCurveInfo.UNCONVERGED,
                np.where(
                    integrated & ~seeds,
                    LightCurveInfo.SUPPORT_UNPROVEN,
                    np.where(
                        integrated & ~support,
                        LightCurveInfo.COVERAGE_UNCERTIFIED,
                        np.where(converged, LightCurveInfo.OK, LightCurveInfo.UNCONVERGED),
                    ),
                ),
            ).astype(np.int8)
            return LightCurveInfo(
                times=time_array,
                magnifications=values,
                status=status,
                value_converged=value_converged,
                support_certified=support,
                diagnostics=raw if with_gradient or with_diagnostics else None,
                seed_support_proven=seeds,
                frontier_discovery_completed=discovery,
                support_required=integrated,
            )

        if self._native.model.source == "single":
            if self._matching_warmup(time_array, merged):
                self._warn_if_warmup_drift(time_array, merged)
                try:
                    values = np.asarray(
                        self._native._magnification_preplanned(
                            time_array,
                            merged,
                            self._warmup_methods.tolist(),
                            self._warmup_profile.resolutions.tolist(),
                        ),
                        dtype=float,
                    ).reshape(-1)
                except RuntimeError:
                    # A stale or unusable plan must still return a per-epoch
                    # status and the best available value from the ordinary
                    # diagnostic route.
                    pass
                else:
                    finite = np.isfinite(values)
                    return LightCurveInfo(
                        times=time_array,
                        magnifications=self._finite_estimates(values),
                        status=np.where(
                            finite, LightCurveInfo.OK,
                            LightCurveInfo.UNCONVERGED,
                        ).astype(np.int8),
                        value_converged=finite,
                    )
            raw = self._native.info(time_array, merged)
            primary = np.asarray(raw.magnifications, dtype=float).reshape(-1)
            finite_source = np.asarray(
                raw.finite_source_magnifications, dtype=float
            ).reshape(-1)
            point_source = np.asarray(
                raw.point_source_magnifications, dtype=float
            ).reshape(-1)
            values = self._finite_estimates(primary, finite_source, point_source)
            raw_statuses = np.asarray(raw.statuses, dtype=object).reshape(-1)
            status = np.asarray([
                LightCurveInfo.OK if item == "ok" else
                LightCurveInfo.SUPPORT_UNPROVEN
                if item in ("unsupported", "unsupported_tolerance") else
                LightCurveInfo.UNCONVERGED
                for item in raw_statuses
            ], dtype=np.int8)
            converged = np.asarray(
                raw.finite_source_converged, dtype=bool
            ).reshape(-1)
            status[(status == LightCurveInfo.OK) & ~converged] = (
                LightCurveInfo.UNCONVERGED
            )
            return LightCurveInfo(
                times=time_array,
                magnifications=values,
                status=status,
                value_converged=converged,
                diagnostics=raw,
            )

        try:
            values = np.asarray(
                self._native(time_array, merged), dtype=float
            ).reshape(-1)
        except RuntimeError as error:
            message = str(error)
            if message.startswith("unsupported"):
                code = LightCurveInfo.SUPPORT_UNPROVEN
            elif message.startswith("numerical error"):
                code = LightCurveInfo.UNCONVERGED
            else:
                raise
            values = np.ones(time_array.shape, dtype=float)
            status = np.full(time_array.shape, code, dtype=np.int8)
            return LightCurveInfo(
                times=time_array,
                magnifications=values,
                status=status,
                value_converged=np.zeros(time_array.shape, dtype=bool),
                support_certified=(
                    np.zeros(time_array.shape, dtype=bool)
                    if code == LightCurveInfo.SUPPORT_UNPROVEN else None
                ),
            )
        finite = np.isfinite(values)
        status = np.where(
            finite, LightCurveInfo.OK, LightCurveInfo.UNCONVERGED
        ).astype(np.int8)
        return LightCurveInfo(
            times=time_array,
            magnifications=self._finite_estimates(values),
            status=status,
            value_converged=finite,
        )

    @staticmethod
    def _finite_estimates(*candidates):
        import numpy as np

        if not candidates:
            return np.empty((0,), dtype=float)
        values = np.full(np.shape(candidates[0]), 1.0, dtype=float)
        for candidate in reversed(candidates):
            candidate = np.asarray(candidate, dtype=float)
            values = np.where(np.isfinite(candidate), candidate, values)
        return values

    def _map_algebraic_trajectory_gradients(self, times, merged, diagnostics):
        """Contract the fused local lens Jacobian with the trajectory Jacobian."""
        import jax
        import jax.numpy as jnp
        import numpy as np
        from .jax_backend import _PARAMETER_ALIASES, _lens_frame_geometry, _normalize_parameters, _value
        from lcbinint_jax._config import require_x64

        require_x64()

        parameters = {_PARAMETER_ALIASES.get(k, k): v for k, v in merged.items()}
        core = ("t0", "u0", "tE", "alpha", "rho", "q", "s")
        extra = tuple(k for k in parameters if k not in core and k != "orbital_motion_mode")
        names = core + extra
        unsupported = {"limb_darkening_c", "limb_darkening_d"} & set(names)
        active = tuple(k for k in names if k not in unsupported)
        # This mapping is the eager native path. Pack the host scalars once
        # and let the compiled transform transfer both arguments at dispatch.
        initial = np.asarray(
            [parameters[k] if k in parameters else _value(parameters, k) for k in active],
            dtype=np.float64,
        )
        epochs = np.atleast_1d(np.asarray(times, dtype=np.float64))

        local = np.asarray(diagnostics["local_gradients"]).reshape(-1, 5)
        budget = diagnostics.get("angular_gradient_budget")
        mapped = error = None
        orbit = self._native.orbital_motion
        orbital = core + ("g1", "g2", "g3")
        defaults = (0., 0., 0.)
        if orbit == "kepler":
            orbital += ("lom_szs", "lom_ar")
            defaults += (0., 1.)
        source_mode = self._native.model.xallarap
        source_motion = source_mode != "none"
        use_native = orbit in ("circular", "kepler") and (not self.parallax or orbit == "circular")
        if source_motion:
            # Fixed native slots for lens motion, parallax and the source.
            # The last element-mode slot is unused. Inc_xa is canonicalized to w2.
            orbital = core + ("g1", "g2", "g3", "lom_szs", "lom_ar", "piEN", "piEE", "xi_1", "xi_2")
            defaults = (0., 0., 0., 0., 1., 0., 0., 0., 0.)
            if source_mode in ("circular_elements", "orbital_elements"):
                orbital += ("period_xa", "w2", "ecc_xa", "peri_xa", None)
                defaults += (1., 0., 0., 0., 0.)
            else:
                orbital += ("w1", "w2", "w3", "xa_szs", "xa_ar")
                defaults += (0., 0., 0., 0., 1.)
            use_native = (orbit in ("static", "circular", "kepler")
                          and self._options.param_type in ("vbm", "vbm_center_of_mass")
                          and initial[4] > 0.)
        elif self.parallax:
            orbital += ("piEN", "piEE")
            defaults += (0., 0.)
        if use_native and not unsupported and all(k in orbital for k in names):
            packed = initial if names == orbital else np.asarray(
                (*initial[:len(core)], *(parameters.get(k, default)
                  for k, default in zip(orbital[len(core):], defaults))), dtype=np.float64)
            basis = None
            if self.parallax:
                projection = getattr(self, "_orbital_parallax_basis", None)
                if projection is None:
                    from .jax_backend import _higher_order_offsets

                    def offsets(t0, epochs):
                        params = {"t0": t0, "piEN": 1., "piEE": 0.}
                        north, east, _ = _higher_order_offsets(
                            self._native, self._options, epochs, params, include_xallarap=False)
                        return north, east

                    @jax.jit
                    def projection(t0, epochs):
                        values, rates = jax.jvp(lambda ref: offsets(ref, epochs), (t0,), (jnp.ones_like(t0),))
                        return jnp.stack((*values, *rates), axis=-1)

                    self._orbital_parallax_basis = projection
                # A fixed observer, sky position and reference date define
                # a linear parallax basis independent of the fitted parameters.
                # Own the time grid so in-place edits cannot reuse a stale basis.
                fixed = self._native.t_ref not in (None, 0.)
                saved = getattr(self, "_fixed_parallax_basis", None)
                if fixed and saved is not None and np.array_equal(saved[0], epochs):
                    basis = saved[1]
                else:
                    basis = np.asarray(projection(packed[0], epochs))
                    if fixed:
                        self._fixed_parallax_basis = (epochs.copy(), basis)
            native = self._native._orbital_gradient_rows(epochs, packed, local, budget, basis)
            if native is not None:
                if budget is None:
                    mapped = native
                else:
                    mapped, error = native
                if names != orbital:
                    cols = [orbital.index(k) for k in names]
                    mapped = mapped[:, cols]
                    if error is not None:
                        error = error[:, cols]

        if mapped is None:
            def geometry(vector, epochs):
                p = dict(parameters, **dict(zip(active, vector)))
                # Restore element-mode inc_xa after differentiating its canonical w2 slot.
                if self._native.model.xallarap != "none":
                    p = _normalize_parameters(p)
                x, y, separation = _lens_frame_geometry(self._native, epochs, p, self._options)
                q = _value(p, "q")
                if self._options.param_type in ("vbm", "vbm_center_of_mass"):
                    q = 1.0 / q
                x, y, rho, q, separation = jnp.broadcast_arrays(
                    x, y, jnp.abs(_value(p, "rho")), q, separation
                )
                return jnp.stack((x, y, rho, q, separation), axis=-1)

            cache_key = active
            cached = getattr(self, "_algebraic_trajectory_jacobian", None)
            if cached is None or cached[0] != cache_key:
                cached = (cache_key, jax.jit(jax.jacfwd(geometry, argnums=0)))
                self._algebraic_trajectory_jacobian = cached
            transform = np.asarray(cached[1](initial, epochs))
            mapped = np.einsum("ni,nip->np", local, transform)
        gradients = mapped
        if unsupported:
            gradients = np.full((len(epochs), len(names)), np.nan)
            gradients[:, [names.index(name) for name in active]] = mapped
            gradients = self._fill_missing_gradient_candidates(
                times, merged, names, gradients,
                force_columns=(names.index(k) for k in unsupported),
            )
        valid = np.asarray(diagnostics["gradient_valid"], dtype=bool).reshape(-1)
        valid = valid & np.all(np.isfinite(gradients), axis=1) & (not unsupported)
        if budget is not None and not unsupported:
            rows = budget["rows"]
            if error is None:
                # Propagate absolute errors before summation so cancellation in a
                # fitted derivative cannot hide quadrature error or roundoff.
                local_error = budget["errors"] + 16 * np.finfo(float).eps * np.abs(local[rows])
                error = np.einsum("ni,nip->np", local_error, np.abs(transform[rows]))
            limit = np.maximum(budget["atol"], budget["rtol"] * np.maximum(1., np.abs(mapped[rows])))
            passed = np.all(np.isfinite(mapped[rows]) & np.isfinite(error) & (error <= limit), axis=1)
            valid[rows] = passed
            if "gradient_stop" in diagnostics:
                for row, ok in zip(rows, passed):
                    diagnostics["gradient_stop"][row] = (
                        "angular_gradient_within_budget" if ok else "angular_gradient_accuracy_limited"
                    )
        diagnostics["gradient_valid"] = valid
        return names, gradients, valid

    def _evaluate_algebraic_boundary_gradients(
        self, times, merged, eligible, diagnostics=None
    ):
        """Return native seven-parameter Jacobians and their validity flags."""
        import numpy as np

        if self._options.finite_source_backend != "algebraic_boundary":
            return None
        model = self._native.model
        if (
            model.lens != "binary"
            or model.source != "single"
            or model.parallax
            or model.xallarap != "none"
            or self._native.orbital_motion != "static"
        ):
            return None

        core_order = ("t0", "u0", "tE", "alpha", "rho", "q", "s")
        if tuple(merged) == core_order and isinstance(diagnostics, dict):
            try:
                mapped = np.asarray(diagnostics["gradients"], dtype=np.float64)
                row_valid = np.asarray(
                    diagnostics["gradient_valid"], dtype=bool
                ).reshape(-1)
            except (KeyError, TypeError, ValueError):
                pass
            else:
                if mapped.size == row_valid.size * len(core_order):
                    return core_order, mapped.reshape(-1, len(core_order)), row_valid

        aliases = {
            "t_0": "t0", "t_E": "tE", "umin": "u0",
            "theta": "alpha", "sep": "s", "rho1": "rho",
        }
        canonical = {}
        for name, value in merged.items():
            canonical[aliases.get(name, name)] = value
        names = []
        for name, value in canonical.items():
            if name == "orbital_motion_mode":
                continue
            try:
                float(value)
            except (TypeError, ValueError):
                continue
            names.append(name)

        core = set(core_order)
        unsupported = {"limb_darkening_c", "limb_darkening_d"} & set(names)
        active = set(names) - unsupported
        if active - core:
            return None

        try:
            time_array = np.asarray(times, dtype=np.float64)
            status_array = np.asarray(eligible, dtype=np.int8).reshape(-1)
        except (TypeError, ValueError):
            return None
        if time_array.ndim == 0:
            time_array = time_array.reshape(1)
        elif time_array.ndim != 1:
            return None
        if status_array.size != time_array.size:
            return None
        gradients = np.full((time_array.size, len(names)), np.nan, dtype=np.float64)
        gradient_valid = np.zeros(time_array.size, dtype=bool)

        if not isinstance(diagnostics, dict):
            return None
        try:
            mapped = np.asarray(diagnostics["gradients"], dtype=np.float64)
            row_valid = np.asarray(diagnostics["gradient_valid"], dtype=bool)
        except (KeyError, TypeError, ValueError):
            return None
        if (
            mapped.size != time_array.size * 7
            or row_valid.size != time_array.size
        ):
            return None
        mapped = mapped.reshape(-1, 7)
        row_valid = row_valid.reshape(-1)
        name_to_core_column = dict(zip(core_order, range(len(core_order))))
        for column, name in enumerate(names):
            if name in name_to_core_column:
                gradients[:, column] = mapped[:, name_to_core_column[name]]
        if unsupported:
            row_valid[:] = False
        gradient_valid[:] = row_valid
        return names, gradients, gradient_valid

    def _fill_missing_gradient_candidates(
        self, times, merged, names, gradients, *, force_columns=()
    ):
        """Use the same value route for finite-difference candidate rows.

        This only fills absent/non-finite components. A finite analytic
        candidate is preserved even when its separate reliability flag is
        false.
        """
        import numpy as np

        try:
            values = np.asarray(gradients, dtype=np.float64).copy()
            time_array = np.asarray(times, dtype=np.float64)
        except (TypeError, ValueError):
            return gradients
        if time_array.ndim == 0:
            time_array = time_array.reshape(1)
        if time_array.ndim != 1 or values.ndim != 2:
            return gradients
        if values.shape != (time_array.size, len(names)):
            return gradients

        aliases = {
            "t_0": "t0", "t_E": "tE", "umin": "u0",
            "theta": "alpha", "sep": "s", "rho1": "rho",
        }
        keys_by_name = {}
        for key in merged:
            keys_by_name.setdefault(aliases.get(key, key), key)
        force_columns = set(force_columns)
        relative_step = np.cbrt(1.0e-7)

        for column, name in enumerate(names):
            key = keys_by_name.get(name, name)
            try:
                center = float(merged[key])
            except (KeyError, TypeError, ValueError):
                continue
            if column not in force_columns:
                rows = np.flatnonzero(~np.isfinite(values[:, column]))
            else:
                rows = np.arange(time_array.size)
            if rows.size == 0:
                continue

            scale = max(abs(center), 1.0e-3)
            if name in ("q", "rho", "s", "tE"):
                scale = max(abs(center), 1.0e-12)
            step = relative_step * scale
            plus = dict(merged)
            minus = dict(merged)
            plus[key] = center + step
            minus[key] = center - step
            selected_times = time_array[rows]
            plus_result = self._evaluate_values(
                selected_times, plus, with_gradient=False
            )
            minus_result = self._evaluate_values(
                selected_times, minus, with_gradient=False
            )
            plus_values = np.asarray(plus_result.magnifications, dtype=np.float64).reshape(-1)
            minus_values = np.asarray(minus_result.magnifications, dtype=np.float64).reshape(-1)
            if plus_values.size != rows.size or minus_values.size != rows.size:
                continue
            candidate = (plus_values - minus_values) / (2.0 * step)
            usable = np.isfinite(candidate)
            values[rows[usable], column] = candidate[usable]

        return values

    def _evaluate_gradients(
        self, times, merged, eligible=None, diagnostics=None
    ):
        if eligible is not None:
            native_result = self._evaluate_algebraic_boundary_gradients(
                times, merged, eligible, diagnostics
            )
            if native_result is not None:
                names, gradients, valid = native_result
                return names, gradients, valid
        try:
            import jax
            import jax.numpy as jnp
        except ImportError as error:
            raise RuntimeError(
                "with_gradient=True requires JAX; install lcbinint with the 'jax' extra"
            ) from error
        import numpy as np
        from .jax_backend import _PARAMETER_ALIASES, magnification

        _register_lightcurve_info_pytree()
        base = dict(merged)
        canonical = {}
        for name, value in merged.items():
            canonical[_PARAMETER_ALIASES.get(name, name)] = value
        base.update(canonical)
        names = []
        values_by_name = {}
        for name, value in canonical.items():
            if name == "orbital_motion_mode":
                continue
            try:
                scalar = jnp.asarray(value, dtype=jnp.float64)
            except (TypeError, ValueError):
                continue
            if scalar.ndim != 0:
                continue
            names.append(name)
            values_by_name[name] = scalar

        unsupported_names = set()
        if self._options.finite_source_backend == "algebraic_boundary":
            unsupported_names.update(
                name for name in names
                if name in ("limb_darkening_c", "limb_darkening_d")
            )
        active_names = [name for name in names if name not in unsupported_names]

        time_array = jnp.asarray(times)
        if time_array.ndim == 0:
            time_array = jnp.reshape(time_array, (1,))
        elif time_array.ndim != 1:
            raise ValueError("times must be a scalar or one-dimensional array")
        epoch_count = int(time_array.shape[0])
        is_traced = any(
            isinstance(leaf, jax.core.Tracer)
            for leaf in jax.tree_util.tree_leaves((time_array, values_by_name))
        )
        if eligible is not None:
            leaves = jax.tree_util.tree_leaves(eligible)
            if not any(isinstance(leaf, jax.core.Tracer) for leaf in leaves):
                eligible_mask = np.asarray(eligible, dtype=np.int8).reshape(-1)
                if eligible_mask.size != epoch_count:
                    raise ValueError("value status and times must have equal length")
        # Value convergence/support are diagnostics. Evaluate a gradient
        # candidate for every requested epoch rather than returning zero for
        # epochs the value diagnostic marked as failed.
        active_times = time_array
        if not active_names:
            gradients = jnp.full(
                (epoch_count, len(names)), jnp.nan, dtype=jnp.float64
            )
            valid = (
                jnp.zeros((epoch_count,), dtype=jnp.bool_)
                if names else jnp.ones((time_array.shape[0],), dtype=jnp.bool_)
            )
            if not is_traced:
                return names, self._fill_missing_gradient_candidates(
                    times, merged, names, np.asarray(gradients),
                    force_columns=range(len(names)),
                ), np.asarray(valid)
            return tuple(names), gradients, valid

        if active_times.shape[0] == 0:
            gradients = jnp.full(
                (epoch_count, len(names)), jnp.nan, dtype=jnp.float64
            )
            valid = jnp.zeros((epoch_count,), dtype=jnp.bool_)
            if not is_traced:
                return names, np.asarray(gradients), np.asarray(valid)
            return tuple(names), gradients, valid

        initial = jnp.stack([values_by_name[name] for name in active_names])
        is_traced = is_traced or any(
            isinstance(leaf, jax.core.Tracer)
            for leaf in jax.tree_util.tree_leaves(initial)
        )

        def evaluate(parameter_vector):
            parameters = dict(base)
            for index, name in enumerate(active_names):
                parameters[name] = parameter_vector[index]
            return jnp.ravel(magnification(
                self._native,
                self._options,
                active_times,
                parameters,
                finite_source_backend=self._options.finite_source_backend,
            ))

        try:
            active_jacobian = jax.jacfwd(evaluate)(initial)
        except (NotImplementedError, RuntimeError):
            gradients = jnp.full(
                (epoch_count, len(names)), jnp.nan, dtype=jnp.float64
            )
            valid = jnp.zeros((time_array.shape[0],), dtype=jnp.bool_)
            if not is_traced:
                return names, self._fill_missing_gradient_candidates(
                    times, merged, names, np.asarray(gradients),
                    force_columns=range(len(names)),
                ), np.asarray(valid)
            return tuple(names), gradients, valid

        finite = jnp.isfinite(active_jacobian)
        active_valid = jnp.all(finite, axis=1)
        gradients = jnp.full(
            (epoch_count, len(names)), jnp.nan, dtype=active_jacobian.dtype
        )
        active_indices = jnp.arange(epoch_count)
        valid = active_valid
        if eligible is not None:
            valid = valid & (jnp.asarray(eligible).reshape(-1) == LightCurveInfo.OK)
        for index, name in enumerate(names):
            if name in active_names:
                gradients = gradients.at[active_indices, index].set(
                    active_jacobian[:, active_names.index(name)]
                )
        if unsupported_names:
            valid = jnp.zeros_like(valid)
        if not is_traced:
            return names, self._fill_missing_gradient_candidates(
                times, merged, names, np.asarray(gradients),
                force_columns=(
                    index for index, name in enumerate(names)
                    if name in unsupported_names
                ),
            ), np.asarray(valid)
        return tuple(names), gradients, valid

    def astrometry(self, times, params=None, *, with_gradient=False, tol=None,
                   exact=False, moment_order=1, **kwargs):
        """Compute flux, image centroid and centroid minus source in lens coordinates.

        For a binary lens, moment_order=2 also returns the flux-normalized
        central image covariance in squared Einstein-radius units.

        Set exact=True to bypass smooth-disk shortcuts. The integration remains
        numerical. The limb coefficient is fixed when taking derivatives.
        """
        from .astrometry import astrometry
        return astrometry(self, times, self._merge_params(params, **kwargs),
                          with_gradient, tol, exact, moment_order)

    def __call__(
        self, times, params=None, *, with_gradient=False,
        with_diagnostics=False, with_astrometry=False, **kwargs
    ):
        """Return magnifications and status, optionally with parameter gradients.

        The returned :class:`LightCurveInfo` is the same record in either
        mode. Set ``with_gradient=True`` to include ``gradients`` and
        ``gradient_valid``. Set ``with_diagnostics=True`` on this same call to
        include detailed backend diagnostics. Both modes use the same selector and value tolerances.
        The gradient mode returns the fused integral and its tangent together. The gradient array keeps the computed candidate at each
        epoch; ``gradient_valid`` separately reports whether that candidate
        passed the backend's reliability checks. Native binary angular gradients use the
        same caustic-contact checks with or without detailed diagnostics. The derivative implementation
        follows the selected backend. The algebraic_boundary backend returns
        (t0, u0, tE, alpha, rho, q, s) for static curves. Dynamic curves append
        additional supplied parameters; inspect gradient_parameters.
        LD-coefficient derivatives are not certified.
        With with_astrometry=True, return AstrometryResult instead.
        """
        if with_astrometry:
            return self.astrometry(times, params, with_gradient=with_gradient, **kwargs)
        merged = params if isinstance(params, dict) and not kwargs else self._merge_params(params, **kwargs)
        options = self._options
        if (not with_diagnostics and options.finite_source_backend == "algebraic_boundary"
                and not options.jax and options.t_lim is None
                and type(times) is np.ndarray and times.ndim == 1 and times.dtype == np.float64):
            fields = algebraic_boundary.lightcurve_value(
                self, times, merged, with_gradient=with_gradient, with_diagnostics=False,
                _info_fields=True, _concrete_only=True)
            if fields is not None and "magnifications" in fields:
                return LightCurveInfo._from_native_fields(times, fields)

        native_algebraic_gradient = (
            with_gradient
            and self._options.finite_source_backend == "algebraic_boundary"
        )
        result = self._evaluate_values(
            times, merged, with_gradient=native_algebraic_gradient,
            with_diagnostics=with_diagnostics,
        )
        if result.gradients is not None:
            return result
        if not with_gradient:
            return (
                result if with_diagnostics or result.diagnostics is None
                else replace(result, diagnostics=None)
            )

        def output_diagnostics():
            if not with_diagnostics:
                return None
            return result.diagnostics

        if (native_algebraic_gradient and (self._native.orbital_motion != "static" or self.parallax
                                           or self._native.model.xallarap != "none")
                and isinstance(result.diagnostics, dict)
                and "local_gradients" in result.diagnostics):
            names, gradients, valid = self._map_algebraic_trajectory_gradients(
                times, merged, result.diagnostics
            )
            return replace(
                result, gradients=gradients, gradient_valid=valid,
                gradient_parameters=names, diagnostics=output_diagnostics(),
            )

        core_gradient_parameters = tuple(result.diagnostics.get("gradient_parameters",
            ("t0", "u0", "tE", "alpha", "rho", "q", "s"))) if isinstance(result.diagnostics, dict) else (
            "t0", "u0", "tE", "alpha", "rho", "q", "s")
        if (
            native_algebraic_gradient
            and isinstance(result.diagnostics, dict)
            and "gradients" in result.diagnostics
            and "gradient_valid" in result.diagnostics
        ):
            # Keep the native candidate and its independent reliability flag.
            gradients = result.diagnostics["gradients"].reshape(
                -1, len(core_gradient_parameters)
            )
            valid = result.diagnostics["gradient_valid"].reshape(-1)
            if gradients.shape[0] == result.status.shape[0] == valid.size:
                return LightCurveInfo(
                    times=result.times,
                    magnifications=result.magnifications,
                    status=result.status,
                    gradients=gradients,
                    gradient_valid=valid,
                    gradient_parameters=core_gradient_parameters,
                    value_converged=result.value_converged,
                    support_certified=result.support_certified,
                    diagnostics=output_diagnostics(),
                    seed_support_proven=result.seed_support_proven,
                    frontier_discovery_completed=result.frontier_discovery_completed,
                    support_required=result.support_required,
                )
        names, gradients, valid = self._evaluate_gradients(
            times, merged, eligible=result.status,
            diagnostics=result.diagnostics,
        )
        return LightCurveInfo(
            times=result.times,
            magnifications=result.magnifications,
            status=result.status,
            gradients=gradients,
            gradient_valid=valid,
            gradient_parameters=tuple(names),
            value_converged=result.value_converged,
            support_certified=result.support_certified,
            diagnostics=output_diagnostics(),
            seed_support_proven=result.seed_support_proven,
            frontier_discovery_completed=result.frontier_discovery_completed,
            support_required=result.support_required,
        )

    def magnification(
        self, times, params=None, *, with_gradient=False,
        with_diagnostics=False, **kwargs
    ):
        return self.__call__(
            times, params, with_gradient=with_gradient,
            with_diagnostics=with_diagnostics, **kwargs
        )

    def magnification_batch(self, times, parameter_rows):
        """Evaluate independent parameter rows with the selected backend.

        Native execution uses one GIL-free C++ call. JAX execution preserves
        the same row-major result shape and composes the public differentiable
        callable for each statically supplied parameter mapping.
        """
        self._validate_backend_combination()
        if not self.supports_fused_light_curve_likelihood:
            raise NotImplementedError(
                "magnification_batch is not implemented for finite_source_backend='algebraic_boundary'"
            )
        self._validate_time_limit(times)
        merged = [self._merge_params(params) for params in parameter_rows]
        if self._options.jax:
            from .jax_backend import magnification_batch

            return magnification_batch(
                self._native, self._options, times, merged
            )
        return self._native.magnification_batch(times, merged)

    @property
    def supports_fused_light_curve_likelihood(self):
        return self._options.finite_source_backend == "default" or self._implicit_xallarap

    def light_curve_log_likelihood_batch(
        self,
        times,
        flux,
        flux_err,
        parameter_rows,
        distribution="gaussian",
        flux_mode="fit",
        nu=4.0,
        source_flux=None,
        blend_flux=None,
    ):
        """Evaluate the selected backend's fused/batched likelihood path."""
        self._validate_backend_combination()
        if not self.supports_fused_light_curve_likelihood:
            raise NotImplementedError(
                "batched likelihood is not implemented for finite_source_backend='algebraic_boundary'"
            )
        self._validate_time_limit(times)
        merged = [self._merge_params(params) for params in parameter_rows]
        if self._options.jax:
            from .jax_backend import light_curve_log_likelihood_batch

            return light_curve_log_likelihood_batch(
                self._native,
                self._options,
                times,
                flux,
                flux_err,
                merged,
                distribution,
                flux_mode,
                nu,
                source_flux,
                blend_flux,
            )
        return self._native.light_curve_log_likelihood_batch(
            times,
            flux,
            flux_err,
            merged,
            distribution,
            flux_mode,
            nu,
            source_flux,
            blend_flux,
        )

    def info(
        self, times, params=None, *, with_gradient=False,
        with_diagnostics=True, **kwargs
    ):
        """Compatibility alias for :meth:`LightCurve.__call__`."""
        return self.__call__(
            times, params, with_gradient=with_gradient,
            with_diagnostics=with_diagnostics, **kwargs
        )

    def source_trajectory(self, times, params=None, **kwargs):
        self._validate_time_limit(times)
        if self._options.jax:
            from .jax_backend import source_trajectory

            return source_trajectory(
                self._native,
                self._options,
                times,
                self._merge_params(params, **kwargs),
            )
        return self._native.source_trajectory(times, **self._merge_params(params, **kwargs))

    def binary_source_components(self, times, params=None, **kwargs):
        """Return individual binary-source curves and trajectories.

        The returned ``BinarySourceComponents`` contains ``source1`` and
        ``source2`` components, each with ``magnification`` and ``trajectory``,
        plus the flux-weighted ``total`` curve. This method requires
        ``LightCurve(source="binary")``.
        """
        self._validate_time_limit(times)
        merged = self._merge_params(params, **kwargs)
        if self._options.jax:
            from .jax_backend import binary_source_components

            return binary_source_components(
                self._native, self._options, times, merged
            )
        return self._native.binary_source_components(times, merged)

    def finite_source_geometry(self, times, params=None, **kwargs):
        """Return trajectory-resolved geometry without solving lens roots."""
        self._validate_time_limit(times)
        if self._options.jax:
            from .jax_backend import finite_source_geometry

            return finite_source_geometry(
                self._native,
                self._options,
                times,
                self._merge_params(params, **kwargs),
            )
        return self._native.finite_source_geometry(
            times, **self._merge_params(params, **kwargs)
        )

    def separation(self, time=None, params=None, **kwargs):
        if params is None and isinstance(time, (dict, Parameters)):
            params = time
            time = None
        merged = self._merge_params(params, **kwargs)
        self._validate_time_limit(time)
        if self._options.jax:
            from .jax_backend import separation

            return separation(
                self._native, self._options, time, merged
            )
        if time is None:
            return self._native.separation(merged)
        return self._native.separation(time, merged)

    def caustics(self, time=None, params=None, **kwargs):
        if params is None and isinstance(time, (dict, Parameters)):
            params = time
            time = None
        merged = self._merge_params(params, **kwargs)
        self._validate_time_limit(time)
        if time is None:
            return self._native.caustics(merged)
        return self._native.caustics(time, merged)

    def critical_curves(self, time=None, params=None, **kwargs):
        if params is None and isinstance(time, (dict, Parameters)):
            params = time
            time = None
        merged = self._merge_params(params, **kwargs)
        self._validate_time_limit(time)
        if time is None:
            return self._native.critical_curves(merged)
        return self._native.critical_curves(time, merged)

    def __getattr__(self, name):
        if name in {
            "algebraic_boundary_magnification",
            "algebraic_boundary_info",
        }:
            raise AttributeError(name)
        return getattr(self._native, name)

    def __repr__(self):
        return repr(self._native)


def _orbital_motion_name(mode):
    if mode == OrbitalMotionMode.CIRCULAR or int(mode) == int(OrbitalMotionMode.CIRCULAR):
        return "circular"
    if mode == OrbitalMotionMode.KEPLER or int(mode) == int(OrbitalMotionMode.KEPLER):
        return "kepler"
    return "static"


def binary_ray_shooting(
    x,
    y,
    *,
    s,
    q,
    rho,
    limb_darkening=None,
    options=None,
    jax=None,
):
    """Evaluate a direct finite binary source with the selected backend.

    ``jax=True`` is the only API difference between native and differentiable
    execution. A public ``Options(jax=True)`` selects the same path; an
    explicit ``jax=...`` argument takes precedence, matching ``LightCurve``.
    """

    if limb_darkening is None:
        limb_darkening = LimbDarkening()
    if options is None:
        options = Options()
    if isinstance(options, Options):
        if options.binary_integration_chart is not None:
            raise ValueError("binary_integration_chart is only supported by LightCurve")
        if options.finite_source_backend not in (None, "default"):
            raise NotImplementedError(
                "finite_source_backend is only supported by LightCurve"
            )
        use_jax = options.jax if jax is None else bool(jax)
        native_options = options._native
    elif isinstance(options, _NativeOptions):
        use_jax = bool(jax) if jax is not None else False
        native_options = options
    else:
        raise TypeError("options must be lcbinint.Options or native Options")
    if use_jax:
        from .jax_backend import binary_ray_shooting as jax_binary_ray_shooting

        return jax_binary_ray_shooting(
            x,
            y,
            s=s,
            q=q,
            rho=rho,
            limb_darkening=limb_darkening,
            options=native_options,
        )
    return _native_binary_ray_shooting(
        x,
        y,
        s=s,
        q=q,
        rho=rho,
        limb_darkening=limb_darkening,
        options=native_options,
    )


__all__ = [
    "obs",
    "Options", "Parameters", "LensParams", "LimbDarkening", "LightCurve",
    "LightCurveInfo", "AstrometryResult", "SourceTrajectory", "BinarySourceComponent",
    "BinarySourceComponents", "GeometryBranches", "Model",
    "OrbitalMotionMode", "XallarapParamType",
    "binary_ray_shooting",
    "image", "ImagePlane",
]
