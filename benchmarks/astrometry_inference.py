"""Steady-state CPU time for binary covariance and derivatives including trajectory."""

from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

import lcbinint as lc


def measure(call, q, times):
    samples = []
    for i in range(13):
        start = perf_counter()
        result = call(q, times)
        if not isinstance(getattr(result, "covariance", None), np.ndarray):
            jax.block_until_ready(result)
        samples.append((perf_counter() - start) * 1e6)
        if hasattr(result, "gradient_valid"):
            if not result.gradient_valid.all():
                raise RuntimeError("unresolved astrometric tangent")
        elif not np.isfinite(result).all():
            raise RuntimeError("nonfinite loss or derivative")
    return np.median(samples[2:])


def benchmark(n, moving):
    model = {}
    params = dict(t0=10063.8, tE=18., u0=.45, alpha=.56, q=.1, s=1.1, rho=.002)
    if moving:
        model.update(orbital_motion="circular", t_ref=10063.7, parallax=True,
                     sky=lc.obs.SkyCoord(269.4084583, -28.6412583))
        params.update(piEN=.018, piEE=.042, g1=.011, g2=-.005, g3=.009)
    t = np.linspace(params["t0"] - 18, params["t0"] + 18, n)
    for traced in (True, False):
        curve = lc.LightCurve(options=lc.Options(jax=traced, coordinates="vbm"), **model)

        def full(q, times):
            return curve.astrometry(times, params, q=q, moment_order=2, with_gradient=True)

        def loss(q, times):
            return jnp.sum(curve.astrometry(times, params, q=q, moment_order=2).covariance)

        calls = [("jax_all", jax.jit(full)), ("jax_loss", jax.jit(jax.value_and_grad(loss)))] \
            if traced else [("numpy_all", full)]
        for name, call in calls:
            us = measure(call, params["q"], t)
            print(f"epochs={n} moving={moving} mode={name} us_per_call={us:.2f}", flush=True)


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    print(lc._native.__file__, jax.__version__, jax.default_backend())
    for moving in (False, True):
        for n in (16, 1024):
            benchmark(n, moving)
