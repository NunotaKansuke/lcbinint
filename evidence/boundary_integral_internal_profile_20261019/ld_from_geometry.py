def ld_from_geometry(prepared_input, w_center: complex | Array, rho: float | Array, *, s: float | Array, q: float | Array, u1: float | Array, n_limb: int=64, external_magnification: Array | None=None, external_estimated_error: Array | None=None, return_state: bool=False, cartesian_root_mode: str='production'):
    """Evaluate one linear-LD source with no retry or post-failure fallback."""
    if n_limb <= 0:
        raise ValueError('n_limb must be positive')
    w_center = jnp.asarray(w_center)
    rho = jnp.asarray(rho, dtype=w_center.real.dtype)
    q = jnp.asarray(q, dtype=w_center.real.dtype)
    u1 = jnp.asarray(u1, dtype=w_center.real.dtype)
    del external_estimated_error
    geometry = prepared_input
    image_limb = geometry.image_limb
    physical_mask = geometry.physical_mask
    neighbors = (geometry.previous_limb, geometry.following_limb, geometry.previous_mask, geometry.following_mask)
    state = geometry.state
    topology = state.topology_uncertain
    ghost = state.ghost_residual_ratio * rho
    limb_topology = state.limb_topology
    route = geometry.route
    use_polar = (route == _UNIFORM_POLAR) | (route == _UNIFORM_POLAR_HIGH) | (route == _UNIFORM_CONDITIONED_POLAR)
    high_polar = route == _UNIFORM_POLAR_HIGH
    high_cartesian = route == _UNIFORM_CARTESIAN_HIGH

    def polar(_):
        support = _angular_support_cells_from_trace(w_center, rho, s=s, q=q, physical_limb=image_limb, physical_mask=physical_mask, topology_uncertain=topology, minimum_ghost_residual=ghost, limb_topology=limb_topology, neighbors=neighbors)

        def evaluate(n_theta, n_radial):
            return _mag_limb_dark_angular_moment_from_support(w_center, rho, s=s, q=q, u1=u1, n_theta=n_theta, n_radial=n_radial, support=support, estimate_radial_error=False)

        def high(_):
            return _fixed_polar_result(evaluate(24, 12), stage=ONE_SHOT_POLAR_HIGH, support_valid=(jnp.sum(~support.tangencies_valid, dtype=jnp.int32) <= 2) & _closed_angular_extrema_parity_valid(support.cells, support.limb_topology) & ~_polar_support_unreliable(w_center, rho, s, q, state, limb_dark=True))

        def regular(_):
            return _fixed_polar_result(evaluate(12, 8), stage=ONE_SHOT_POLAR, support_valid=jnp.all(support.tangencies_valid) & _closed_angular_extrema_parity_valid(support.cells, support.limb_topology) & ~_polar_support_unreliable(w_center, rho, s, q, state, limb_dark=True))

        def radial(_):
            (buried_contact, critical_angle) = _buried_caustic_contact_angle(w_center, rho, s, q, state)
            (critical_support, critical_split) = _split_angular_support_at_angle(support, critical_angle, enabled=buried_contact)
            conditioned_support = _split_overlapping_angular_support(critical_support, image_limb, physical_mask, parts=3)
            high_conditioned_order = jnp.any(~conditioned_support.tangencies_valid)

            def high_order(_):
                return _mag_limb_dark_angular_moment_gk15_pair_from_support(w_center, rho, s=s, q=q, u1=u1, support=conditioned_support)[1]

            def standard_order(_):
                return _mag_limb_dark_angular_moment_from_support(w_center, rho, s=s, q=q, u1=u1, n_theta=12, n_radial=10, support=conditioned_support, estimate_radial_error=False)
            fine = jax.lax.cond(jax.lax.stop_gradient(high_conditioned_order), high_order, standard_order, operand=None)
            nonempty = support.cells[:, 1] > support.cells[:, 0]
            full_chart = jnp.all(support.active == nonempty)
            buried_contact_resolved = full_chart & buried_contact & critical_split
            unreliable = _polar_support_unreliable(w_center, rho, s, q, state, limb_dark=True, buried_contact_resolved=buried_contact_resolved)
            partition_valid = full_chart | (jnp.sum(~support.tangencies_valid, dtype=jnp.int32) <= 2) & _closed_angular_extrema_parity_valid(support.cells, support.limb_topology)
            return _fixed_polar_result(fine, stage=ONE_SHOT_POLAR_HIGH, support_valid=partition_valid & ~unreliable)
        selected = jax.lax.cond(route == _UNIFORM_CONDITIONED_POLAR, radial, lambda _: jax.lax.cond(high_polar, high, regular, operand=None), operand=None)
        return selected._replace(stage=jnp.where(route == _UNIFORM_CONDITIONED_POLAR, jnp.int32(ONE_SHOT_RADIAL), selected.stage))

    def cartesian(_):
        primary_axis = geometry.primary_axis
        primary_support = geometry.primary_support
        root_mode = 'companion' if cartesian_root_mode == 'production' else cartesian_root_mode

        def fixed_gk15(_):
            (fine, _) = _mag_limb_dark_cartesian_gk15_from_support(w_center, rho, s=s, q=q, u1=u1, axis=primary_axis, support=primary_support, root_mode=root_mode)
            return _fixed_cartesian_result(fine, stage=jnp.where(high_cartesian, jnp.int32(ONE_SHOT_CARTESIAN_HIGH), jnp.int32(ONE_SHOT_CARTESIAN)))
        if external_magnification is None:
            return fixed_gk15(None)

        def fixed_external_route(_):
            primary = _mag_limb_dark_cartesian_impl(w_center, rho, s=s, q=q, u1=u1, n_slice=7, n_profile=8, n_limb=n_limb, axis=primary_axis, support=primary_support, root_mode=root_mode, bernstein_capacity=8, return_info=True)
            return _fixed_cartesian_result(primary, stage=ONE_SHOT_CARTESIAN)
        return jax.lax.cond(jax.lax.stop_gradient(route == _UNIFORM_CARTESIAN_EXTERNAL), fixed_external_route, fixed_gk15, operand=None)
    result = jax.lax.cond(use_polar, polar, cartesian, operand=None)
    unresolved = _unresolved_distant_topology(w_center, rho, s, q, state, use_polar, limb_dark=True)
    result = result._replace(status=jnp.where(unresolved, jnp.bitwise_or(result.status, jnp.int32(ONE_SHOT_UNRESOLVED_GEOMETRY)), result.status))
    return (result, state) if return_state else result
