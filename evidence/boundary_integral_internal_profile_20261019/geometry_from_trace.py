def geometry_from_trace(trace_input, w_center: Array, rho: Array, *, s: Array, q: Array, n_limb: int, external_available: bool) -> OneShotGeometryPrepared:
    """Trace and route one source without evaluating a brightness moment."""
    (image_limb, physical_mask, neighbors, state) = trace_input
    safe_magnitude = jnp.maximum(jnp.abs(w_center), jnp.finfo(w_center.real.dtype).tiny)
    source_normal_axis = jnp.where(jnp.abs(w_center) > 0.0, 1j * w_center / safe_magnitude, jnp.asarray(1.0 + 0j, dtype=w_center.dtype))
    source_radial_axis = jnp.where(jnp.abs(w_center) > 0.0, w_center / safe_magnitude, jnp.asarray(1.0 + 0j, dtype=w_center.dtype))
    small_source = rho <= _SMALL_SOURCE_RADIAL_CHART
    primary_axis = jnp.where(small_source, source_radial_axis, source_normal_axis)
    routing_axis = primary_axis * jnp.exp(1j * jnp.deg2rad(jnp.asarray(22.5, dtype=w_center.real.dtype)))
    source_ratio = jnp.abs(w_center) / jnp.maximum(rho, jnp.finfo(rho.dtype).tiny)
    annular = state.polar_conditioning >= 25.0
    routing_candidate = annular | state.limb_topology & (state.active_images_min == 3) & (state.active_images_max == 5) & (state.polar_conditioning >= 10.0)
    common = dict(topology_uncertain=jnp.asarray(False), minimum_ghost_residual=state.ghost_residual_ratio * rho, limb_topology=state.limb_topology, maximum_extrema=20, neighbors=neighbors)

    def build_routing_support(_):
        return _cartesian_support_cells_from_trace(image_limb, physical_mask, axis=routing_axis, **common)

    def empty_routing_support(_):
        return (jnp.zeros((19, 2), dtype=w_center.real.dtype), jnp.zeros((19,), dtype=bool), jnp.asarray(False), jnp.asarray(jnp.inf, dtype=w_center.real.dtype), jnp.asarray(False))
    routing_support = jax.lax.cond(jax.lax.stop_gradient(routing_candidate), build_routing_support, empty_routing_support, operand=None)
    (routing_cells, routing_active, *_) = routing_support
    routing_widths = jnp.where(routing_active, routing_cells[:, 1] - routing_cells[:, 0], 0.0)
    routing_total_width = jnp.sum(routing_widths)
    routing_max_fraction = jnp.max(routing_widths) / jnp.maximum(routing_total_width, jnp.finfo(w_center.real.dtype).tiny)
    contact = annular & (source_ratio >= 0.7) & (source_ratio <= 1.3)
    high_polar = contact | state.topology_uncertain & (q <= 0.001)
    high_cartesian = state.ghost_residual_ratio <= 2.0
    fragmented_annulus = annular & (routing_max_fraction <= 0.55)
    exposed_distant_fold = state.limb_topology & (state.active_images_min == 3) & (state.active_images_max == 5) & (state.ghost_residual_ratio <= 1.1) & (state.polar_conditioning <= 2.0) & (source_ratio >= 10.0)
    central_planetary_topology = state.topology_uncertain & (source_ratio <= 10.0)
    long_topology_arc = state.limb_topology & (state.polar_conditioning >= 15.0)
    use_polar = fragmented_annulus | exposed_distant_fold | central_planetary_topology
    needs_internal = ~jnp.asarray(external_available) | state.topology_uncertain | (state.ghost_residual_ratio <= 5.0) | (state.active_images_min == 5) & (state.polar_conditioning >= 10.0) & (source_ratio <= 6.0)
    cartesian_route = jnp.where(needs_internal, jnp.int32(_UNIFORM_CARTESIAN_INTERNAL), jnp.int32(_UNIFORM_CARTESIAN_EXTERNAL))
    cartesian_route = jnp.where(high_cartesian, jnp.int32(_UNIFORM_CARTESIAN_HIGH), cartesian_route)
    polar_route = jnp.where(high_polar, jnp.int32(_UNIFORM_POLAR_HIGH), jnp.int32(_UNIFORM_POLAR))
    standard_route = jnp.where(use_polar, polar_route, cartesian_route)
    resonant_radial = (q <= 0.001) & (jnp.abs(jnp.log(s)) <= 1.5 * jnp.cbrt(q))
    route = jnp.where(state.limb_topology & ~use_polar, jnp.int32(_UNIFORM_CARTESIAN_HIGH), standard_route)
    route = jnp.where(resonant_radial | central_planetary_topology | long_topology_arc, jnp.int32(_UNIFORM_CONDITIONED_POLAR), route)
    route = jnp.where(small_source & (route == _UNIFORM_POLAR_HIGH), jnp.int32(_UNIFORM_CARTESIAN_HIGH), route)
    route_is_polar = (route == _UNIFORM_POLAR) | (route == _UNIFORM_POLAR_HIGH) | (route == _UNIFORM_CONDITIONED_POLAR)

    def build_primary_support(_):
        return _cartesian_support_cells_from_trace(image_limb, physical_mask, axis=primary_axis, **common)
    primary_support = jax.lax.cond(~jax.lax.stop_gradient(route_is_polar), build_primary_support, lambda _: routing_support, operand=None)
    return OneShotGeometryPrepared(image_limb, physical_mask, *neighbors, state, primary_axis, primary_support, jax.lax.stop_gradient(route))
