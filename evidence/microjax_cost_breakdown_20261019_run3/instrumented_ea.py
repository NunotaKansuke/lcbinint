def counted_roots(coeffs: jax.Array, initial_roots: Optional[jax.Array]=None, tol: float=1e-12, max_iter: int=_DEFAULT_MAX_ITER) -> jax.Array:
    """Compute all roots via the Ehrlich–Aberth method with early stopping.

    Parameters
    ----------
    coeffs : jax.Array
        Polynomial coefficients with shape ``(n+1,)`` in ``polyval`` order
        (``c0 * x**n + ... + cn``). Real or complex values are supported.
    initial_roots : Optional[jax.Array], optional
        Complex initial guesses with shape ``(n,)``. When ``None`` (default),
        the solver places points uniformly on the circle defined by a Cauchy
        bound.
    tol : float, optional
        Absolute update tolerance per root. A root is considered converged when
        ``abs(delta) <= tol``. Defaults to ``1e-12``.
    max_iter : int, optional
        Maximum number of iterations. Defaults to ``_DEFAULT_MAX_ITER``.

    Returns
    -------
    jax.Array
        Complex roots with shape ``(n,)`` in unspecified order.

    Notes
    -----
    Reverse/forward automatic differentiation is supported via implicit
    differentiation (``custom_jvp``); gradients do not depend on the number of
    Ehrlich–Aberth iterations executed.
    """
    coeffs = _as_complex(coeffs)
    n = coeffs.shape[0] - 1
    assert n >= 1, 'Polynomial degree must be >= 1'
    if initial_roots is None:
        r = _cauchy_radius(coeffs)
        k = jnp.arange(n)
        initial_roots = r * jnp.exp(2j * jnp.pi * k / n)
    else:
        initial_roots = _as_complex(initial_roots)
    dcoeffs = _polyder_coeffs(coeffs)
    eps = jnp.finfo(initial_roots.real.dtype).eps * 10

    def cond_fun(carry):
        (it, roots, done) = carry
        return jnp.logical_and(it < max_iter, jnp.any(~done))

    def body_fun(carry):
        (it, roots, done) = carry
        (new_roots, update) = _ea_step(roots, coeffs, dcoeffs, eps)
        err = jnp.abs(update)
        done_now = err <= tol
        return (it + 1, jnp.where(done[:, None], roots[:, None], new_roots[:, None]).squeeze(-1), done | done_now)
    init_done = jnp.zeros((n,), dtype=bool)
    init_state = (jnp.array(0, dtype=jnp.int32), initial_roots, init_done)
    (iterations, roots, done) = lax.while_loop(cond_fun, body_fun, init_state)

    def _clean_real_roots(roots: jax.Array, coeffs: jax.Array) -> jax.Array:
        """Zero-out tiny imaginary parts for nearly real-coefficient polynomials."""
        imag = jnp.imag(coeffs)
        all_real = jnp.all(jnp.abs(imag) < 10 * tol)

        def clean(r):
            im = jnp.imag(r)
            re = jnp.real(r)
            im_clean = jnp.where(jnp.abs(im) < 10 * tol, 0.0, im)
            return re + 1j * im_clean
        return lax.cond(all_real, clean, lambda r: r, roots)
    roots = _clean_real_roots(roots, coeffs)
    return (roots, iterations, done)
