"""Unresolved, dark-lens astrometry in Einstein-radius units."""

from dataclasses import dataclass, fields
from functools import lru_cache

import numpy as np

from . import _lcbinint as _native
from . import jax_backend as backend


@dataclass(frozen=True)
class AstrometryResult:
    """Epoch arrays in the lens frame. The final coordinate axis is (x, y).

    Jacobians append a parameter axis. Method codes are -1 (unresolved),
    0 (point), 1 (smooth disk), and 2 (angular integral). Convergence flags refer to
    numerical estimates, not rigorous error bounds.
    """

    times: object
    magnifications: object
    source: object
    centroid: object
    shift: object
    value_converged: object
    method: object
    nodes: object
    centroid_error: object
    magnification_error: object
    gradients: object = None
    centroid_gradients: object = None
    shift_gradients: object = None
    gradient_valid: object = None
    gradient_parameters: tuple = ()
    covariance: object = None
    covariance_gradients: object = None
    covariance_error: object = None
    covariance_gradient_error: object = None


_CORE = ("t0", "u0", "tE", "alpha", "rho", "q", "s")
_TRIPLE = ("q2", "sep2", "ang")
_DYNAMIC = ("piEN", "piEE", "g1", "g2", "g3", "lom_szs", "lom_ar",
            "xi_1", "xi_2", "period_xa", "ecc_xa", "peri_xa", "w1", "w2",
            "w3", "xa_szs", "xa_ar")


def _frame(xp, curve, t, p, dynamic, vbm, triple):
    if dynamic:
        x, y, s = backend._lens_frame_geometry(curve._native, t, p, curve.options)
        source = x + 1j * y
    else:
        tau = (t - p["t0"]) / p["tE"]
        phase = xp.exp((1j if vbm else -1j) * p["alpha"])
        source = (tau + 1j * p["u0"]) * phase
        s = p["s"]
    q = p["q"]
    rho = xp.abs(p["rho"]) if curve._native.model.finite_source else 0.
    if triple:
        q2 = p["q2"]
        total = 1 + q + q2
        d = p["sep2"] * xp.exp(1j * p["ang"])
        if vbm:
            origin = s * q / (1 + q)
            axis, third = -s, -d
        else:
            origin = -s * (q + q2) / total
            axis = s + q2 / (q + q2) * d
            third = axis - d
        rotation = axis / xp.abs(axis)
        b = xp.conj(rotation) * third
        params = (rho, q / total, q2 / total, xp.abs(axis), b.real, b.imag)
    else:
        origin, rotation = 0., -1. if vbm else 1.
        params = (rho, q, s)
    local = xp.conj(rotation) * (source - origin)
    geometry = xp.stack(xp.broadcast_arrays(local.real, local.imag, *params), axis=-1)
    return geometry, source, origin, rotation


def _static_jacobian(curve, t, p, frame, vbm, triple):
    """Vectorized analytic tangent of the source, translation and rotation."""
    n = 10 if triple else 7
    v = np.eye(n)
    dt, du, de, da, dr, dq, ds = v[:7]
    _, source, origin, rotation = frame
    tau = (t - p["t0"]) / p["tE"]
    sign = 1j if vbm else -1j
    dw = np.exp(sign * p["alpha"]) * (
        1j * du - (dt + tau[:, None] * de) / p["tE"]
    ) + sign * source[:, None] * da
    dr = dr * np.sign(p["rho"]) if curve._native.model.finite_source else dr * 0.
    if triple:
        dq2, dsep, dang = v[7:]
        q, q2, s = p["q"], p["q2"], p["s"]
        total, dtotal = 1 + q + q2, dq + dq2
        dm1 = (dq - q / total * dtotal) / total
        dm2 = (dq2 - q2 / total * dtotal) / total
        phase = np.exp(1j * p["ang"])
        d = p["sep2"] * phase
        dd = phase * dsep + 1j * d * dang
        if vbm:
            do = ds * q / (1 + q) + s * dq / (1 + q)**2
            axis, third, dax, db = -s, -d, -ds, -dd
        else:
            do = -(dm1 + dm2) * s - (q + q2) / total * ds
            fraction = q2 / (q + q2)
            axis = s + fraction * d
            third = axis - d
            dax = ds + fraction * dd + d * (dq2 - fraction * dtotal) / (q + q2)
            db = dax - dd
        length = abs(axis)
        dlength = (np.conj(rotation) * dax).real
        drot = (dax - rotation * dlength) / length
        db = np.conj(rotation) * db + np.conj(drot) * third
        params = (dr, dm1, dm2, dlength, db.real, db.imag)
    else:
        do = drot = np.zeros(n)
        params = (dr, dq, ds)
    dl = np.conj(rotation) * (dw - do) + np.conj(drot) * (source - origin)[:, None]
    return np.stack(np.broadcast_arrays(dl.real, dl.imag, *params), axis=1), dw, do, drot


@lru_cache(32)
def _trajectory(curve, names, vbm, triple, gradient):
    """Compile the higher-order trajectory once for repeated NumPy calls."""
    import jax
    import jax.numpy as jnp

    def frame(vector, t):
        params = dict(zip(names, vector))
        if "w2" in params:
            params["inc_xa"] = params["w2"]
        result = _frame(jnp, curve, t, params, True, vbm, triple)
        return (result, result) if gradient else result

    return jax.jit(jax.jacfwd(frame, has_aux=True) if gradient else frame)


@lru_cache(None)
def _register_ffi():
    import jax
    target = "lcbinint_astrometry_cpu"
    jax.ffi.register_ffi_target(target, _native._astrometry_ffi(), platform="cpu")
    return target


@lru_cache(32)
def _jax_kernel(limb, tol, exact, explicit, moment_order):
    import jax
    import jax.numpy as jnp

    width = 6 if moment_order == 2 else 3
    full_error = moment_order == 2 and explicit

    use_ffi = (hasattr(_native, "_astrometry_ffi") and hasattr(jax, "ffi")
               and jax.default_backend() == "cpu")

    def callback(x, grad):
        data, errors, info = _native._astrometry(x, limb, tol, grad, exact, moment_order)
        return data, errors if full_error else errors[:, 0].copy(), info

    def run(x, grad):
        n, k = x.shape
        shape = (n, 1 + k * grad, width)
        if use_ffi:
            outputs = (jax.ShapeDtypeStruct(shape, jnp.float64),
                       jax.ShapeDtypeStruct(shape if full_error else (n, 1, width), jnp.float64),
                       jax.ShapeDtypeStruct((n, 4), jnp.int32))
            call = jax.ffi.ffi_call(_register_ffi(), outputs, vmap_method="sequential")
            data, error, info = call(x, limb=np.float64(limb), tol=np.float64(tol),
                                     exact=np.bool_(exact))
            return data, error if full_error else error[:, 0], info
        signature = (jax.ShapeDtypeStruct(shape, jnp.float64),
                     jax.ShapeDtypeStruct(shape if full_error else (n, width), jnp.float64),
                     jax.ShapeDtypeStruct((n, 4), jnp.int32))
        return jax.pure_callback(lambda y: callback(y, grad), signature, x,
                                 vmap_method="sequential")

    @jax.custom_jvp
    def kernel(x):
        return run(x, explicit)

    @kernel.defjvp
    def jvp(primals, tangents):
        if explicit:
            raise NotImplementedError("second derivatives of astrometry are unavailable")
        data, error, info = run(primals[0], True)
        jac = jnp.where(info[:, 1, None, None] != 0, data[:, 1:], jnp.nan)
        dy = jnp.einsum("nki,nk->ni", jac, tangents[0])
        return ((data[:, :1], error, info),
                (dy[:, None], jnp.zeros_like(error), jnp.zeros(info.shape, jax.dtypes.float0)))

    return kernel


@lru_cache(None)
def _register_result():
    import jax
    jax.tree_util.register_dataclass(
        AstrometryResult, data_fields=[f.name for f in fields(AstrometryResult)
                                       if f.name != "gradient_parameters"],
        meta_fields=["gradient_parameters"])


def _symmetric(xp, components):
    """Expand the native xx, xy, yy columns, preserving a final parameter axis."""
    xx, xy, yy = (components[:, j] for j in range(3))
    return xp.stack((xp.stack((xx, xy), axis=1), xp.stack((xy, yy), axis=1)), axis=1)


def astrometry(curve, times, params, with_gradient, tol, exact, moment_order=1):
    native, options = curve._native, curve.options
    if native.source != "single" or native.lens not in ("binary", "triple"):
        raise NotImplementedError("astrometry requires one source and a binary or triple lens")
    if (not isinstance(moment_order, (int, np.integer)) or isinstance(moment_order, bool)
            or moment_order not in (1, 2)):
        raise ValueError("moment_order must be 1 or 2")
    if moment_order == 2 and native.lens != "binary":
        raise NotImplementedError("moment_order=2 requires a binary lens")
    if options.param_type not in ("vbm", "vbm_center_of_mass", "center_of_mass"):
        raise NotImplementedError("astrometry requires VBM or center_of_mass coordinates")
    curve._validate_time_limit(times)
    supplied = backend._normalize_parameters(params)
    valid_q2 = backend._validate_curve_parameters(native, supplied)
    c, d = backend._limb_darkening(native, supplied)
    if backend._concrete_float(c) is None or backend._concrete_float(d) is None:
        raise NotImplementedError("astrometric limb coefficients must be static")
    if float(d) != 0:
        raise NotImplementedError("astrometry supports uniform and linear limb darkening")
    if tol is None:
        absolute, relative = backend._integration_tolerances(options, native.lens)
        tol = min(x for x in (absolute, relative) if x > 0)
    if not (0 <= float(c) <= 1 and 0 < tol < np.inf):
        raise ValueError("expected 0 <= limb_darkening_c <= 1 and finite positive tol")
    triple = native.lens == "triple"
    vbm = options.param_type != "center_of_mass"
    dynamic = (native.model.parallax or native.model.xallarap != "none"
               or native.orbital_motion != "static")
    p = {**backend._DEFAULT_PARAMETERS, **supplied}
    for key in (("tE", "s", "q", "sep2") if triple else ("tE", "s", "q")):
        value = backend._concrete_float(p[key])
        if value is not None and not 0 < value < np.inf:
            raise ValueError(f"{key} must be positive and finite")
    names = _CORE + (_TRIPLE if triple else ())
    if dynamic:
        names += tuple(k for k in _DYNAMIC if k in supplied)
    xp = np
    if options.jax or dynamic:
        import jax
        import jax.numpy as jnp
        from lcbinint_jax._config import require_x64
        require_x64()
        xp = jnp
    t = xp.atleast_1d(xp.asarray(times, dtype=xp.float64))
    if t.ndim != 1:
        raise ValueError("astrometry expects scalar or one-dimensional times")
    if dynamic and not options.jax:
        compute = _trajectory(curve, names, vbm, triple, with_gradient)
        result = compute(np.asarray([p[k] for k in names], dtype=float), t)
        if with_gradient:
            jac, frame = result
        else:
            frame = result
    elif with_gradient and xp is not np:
        def mapped(vector):
            params = {**p, **dict(zip(names, vector))}
            if "w2" in params:
                params["inc_xa"] = params["w2"]
            result = _frame(xp, curve, t, params, dynamic, vbm, triple)
            return result, result
        jac, frame = jax.jacfwd(mapped, has_aux=True)(xp.array([p[k] for k in names], dtype=float))
    else:
        frame = _frame(xp, curve, t, p, dynamic, vbm, triple)
        if with_gradient:
            jac = _static_jacobian(curve, t, p, frame, vbm, triple)
    geom, source, origin, rotation = frame
    if options.jax:
        _register_result()
        mask = backend._time_limit_mask(native, options, t)
        if valid_q2 is not None:
            mask = mask & valid_q2
        # Invalid proposals in a traced fit must stay local to their rows.
        mask = mask & xp.all(xp.isfinite(geom), axis=1) & (p["tE"] > 0)
        mask = mask & (p["q"] > 0) & (p["s"] > 0)
        if triple:
            mask = mask & (p["sep2"] > 0) & (geom[:, 3] + geom[:, 4] < 1.)
        safe = xp.array([1., 1., 0., .1, .1, 1., 0., 1.] if triple
                        else [1., 1., 0., .1, 1.])
        data, error, info = _jax_kernel(float(c), tol, exact, with_gradient, moment_order)(
            xp.where(mask[:, None], geom, safe))
        if moment_order == 2 and with_gradient:
            errors, error = error, error[:, 0]
        data = xp.where(mask[:, None, None], data, xp.nan)
    else:
        xp = np
        mask = True
        source, origin, rotation = map(np.asarray, (source, origin, rotation))
        data, errors, info = _native._astrometry(geom, c, tol, with_gradient, exact, moment_order)
        error = errors[:, 0]

    def xy(z):
        return xp.stack((z.real, z.imag), axis=-1)

    local = data[:, 0, 1] + 1j * data[:, 0, 2]
    center = origin + rotation * local
    if triple:
        finite = xp.where(xp.isfinite(error[:, 1:]), error[:, 1:], 0.)
        err = xp.abs(rotation.real) * finite + xp.abs(rotation.imag) * finite[:, ::-1]
        err = xp.where((info[:, 2] >= 0)[:, None], err, xp.inf)
    else:
        err = error[:, 1:3]
    method, flux_error = info[:, 2], error[:, 0]
    if options.jax:
        method = xp.where(mask, method, -1)
        err = xp.where(mask[:, None], err, xp.inf)
        flux_error = xp.where(mask, flux_error, xp.inf)
    extra = {}
    if with_gradient:
        transform, dw, do, drot = map(xp.asarray, jac)
        values = data[:, 1:].swapaxes(1, 2) @ transform
        dc = do + drot * local[:, None] + rotation * (values[:, 1] + 1j * values[:, 2])
        grads = xy(dc).swapaxes(1, 2)
        ok = (info[:, 1] != 0) & mask & xp.all(xp.isfinite(values), axis=(1, 2))
        ok = ok & xp.all(xp.isfinite(dc - dw), axis=1)
        extra = dict(gradients=values[:, 0], centroid_gradients=grads,
                     shift_gradients=xy(dc - dw).swapaxes(1, 2),
                     gradient_valid=ok, gradient_parameters=names)
    if moment_order == 2:
        # Binary coordinates differ by translation and R = +/- identity.
        # Thus R Q R^T = Q, including when the separation varies with time.
        cov_error = error[:, 3:]
        if options.jax:
            cov_error = xp.where(mask[:, None], cov_error, xp.inf)
        extra.update(covariance=_symmetric(xp, data[:, 0, 3:]),
                     covariance_error=_symmetric(xp, cov_error))
        if with_gradient:
            # Propagate the local absolute errors through the same Jacobian.
            usable = xp.isfinite(errors[:, 1:, 3:])
            local_errors = xp.where(usable, errors[:, 1:, 3:], 0.)
            grad_error = local_errors.swapaxes(1, 2) @ xp.abs(transform)
            grad_error = xp.where((ok & xp.all(usable, axis=(1, 2)))[:, None, None],
                                  grad_error, xp.inf)
            extra.update(covariance_gradients=_symmetric(xp, values[:, 3:]),
                         covariance_gradient_error=_symmetric(xp, grad_error))
    return AstrometryResult(xp.asarray(t), data[:, 0, 0], xy(source), xy(center),
                            xy(center - source), (info[:, 0] != 0) & mask,
                            method, info[:, 3], err, flux_error, **extra)
