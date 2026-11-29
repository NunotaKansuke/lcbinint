def uniform_from_geometry(prepared_input, w_center: complex | Array, rho: float | Array, *, s: float | Array, q: float | Array, n_limb: int=64, external_magnification: Array | None=None, external_estimated_error: Array | None=None, return_state: bool=False, cartesian_root_mode: str='production', polar_root_mode: str='companion'):
    """Evaluate one uniform source with no retry or post-failure fallback.

    ``polar_root_mode`` accepts ``companion`` (the production default),
    ``ea_fixed20/24/28`` for explicit fixed EA schedules, and ``ea_auto20``
    to use EA only for the large support-certification batches while retaining
    companion roots for the small quadrature-cell batches.
    """
    if n_limb <= 0:
        raise ValueError('n_limb must be positive')
    w_center = jnp.asarray(w_center)
    rho = jnp.asarray(rho, dtype=w_center.real.dtype)
    q = jnp.asarray(q, dtype=w_center.real.dtype)
    del external_estimated_error
    prepared = prepared_input
    branches = tuple((lambda _, selected_route=selected_route: _solve_uniform_one_shot_prepared(prepared, w_center, rho, s=s, q=q, route=selected_route, external_magnification=external_magnification, cartesian_root_mode=cartesian_root_mode, polar_root_mode=polar_root_mode) for selected_route in range(_UNIFORM_ROUTE_COUNT)))
    result = jax.lax.switch(prepared.route, branches, operand=None)
    selected_polar = (prepared.route == _UNIFORM_POLAR) | (prepared.route == _UNIFORM_POLAR_HIGH)
    selected_complete_chart = selected_polar | (prepared.route == _UNIFORM_CONDITIONED_POLAR)
    unresolved = _unresolved_distant_topology(w_center, rho, s, q, prepared.state, selected_complete_chart, limb_dark=False)
    result = result._replace(status=jnp.where(unresolved, jnp.bitwise_or(result.status, jnp.int32(ONE_SHOT_UNRESOLVED_GEOMETRY)), result.status))
    return (result, prepared.state) if return_state else result
