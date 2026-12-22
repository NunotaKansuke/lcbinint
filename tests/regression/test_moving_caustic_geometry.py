"""Moving geometry must retain fold and enclosed-caustic image components."""
import numpy as np
import pytest


@pytest.mark.parametrize("q", [.001, 1., 1000.])
@pytest.mark.parametrize("limb", [0., .5])
def test_moving_seeds_match_individual_geometry(q, limb):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from lcbinint_jax import binary_algebraic_boundary_batch_ffi as call
    from test_binary_caustic_enclosure import _independent_caustic

    separations = np.array([.7, .700001, 1., 1.000001, 2., 2.000001])
    sources = []
    for i, s in enumerate(separations):
        caustic = _independent_caustic(s, q)
        # Alternate a generic fold and a cusp; the source straddles the
        # caustic, so centre images alone need not cover all image components.
        z = caustic[173] if i % 2 == 0 else caustic[np.argmax(caustic.real)]
        sources.append(z + .0003 + .0001j)
    x = jnp.asarray(np.real(sources)); y = jnp.asarray(np.imag(sources))
    s = jnp.asarray(separations)
    def evaluate(xx, yy, ss):
        return call(xx, yy, ss, q, .003, limb_c=limb,
                    absolute_tolerance=1e-6, relative_tolerance=1e-6)
    moving = np.asarray(evaluate(x, y, s))
    individual = np.concatenate([np.asarray(evaluate(x[i:i+1], y[i:i+1], s[i]))
                                 for i in range(len(s))])
    assert np.isfinite(moving).all()
    np.testing.assert_allclose(moving, individual, rtol=5e-6, atol=5e-6)
    reverse = np.asarray(jax.grad(lambda xx: jnp.sum(evaluate(xx, y, s)))(x))
    separate = np.concatenate([np.asarray(jax.grad(
        lambda xx: jnp.sum(evaluate(xx, y[i:i+1], s[i])))(x[i:i+1]))
        for i in range(len(s))])
    assert np.isfinite(reverse).all()
    np.testing.assert_allclose(reverse, separate, rtol=5e-4, atol=5e-4)


def test_constant_vector_separation_uses_scalar_route():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from lcbinint_jax import binary_algebraic_boundary_batch_ffi as call

    x = jnp.array([.013734066219337121, .0139])
    y = jnp.array([.002045400548530131, .0061])
    s = .5293689772540676

    def evaluate(separation, x):
        return call(x, y, separation, 128.91306496585582, .0026539089695669887,
                    limb_c=.55845, absolute_tolerance=1e-4, relative_tolerance=1e-4)

    scalar = jax.value_and_grad(lambda xx: evaluate(s, xx).sum())(x)
    broadcast = jax.value_and_grad(lambda xx: evaluate(jnp.full_like(xx, s), xx).sum())(x)
    for left, right in zip(scalar, broadcast):
        np.testing.assert_array_equal(left, right)

    # Matching values alone did not detect the old uncertified radial route.
    for sep in (s, jnp.full_like(x, s), jnp.array([s, s + 1e-5])):
        result = call(x, y, sep, 128.91306496585582, .0026539089695669887,
                      limb_c=.55845, absolute_tolerance=1e-4, relative_tolerance=1e-4,
                      return_info=True)
        assert np.all(result.support_required)
        assert np.all(result.support_certified)
        assert np.all(result.value_converged)
        budget = 1e-4 * np.maximum(1., np.abs(result.magnification))
        assert np.all((result.value_error >= 0) & (result.value_error <= budget))


def test_moving_extreme_mass_ratio_retains_finite_gradient():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from lcbinint_jax import binary_algebraic_boundary_batch_ffi as call

    s = jnp.array([.53460147483028242, .53460147483028242 + 1e-10])
    x = jnp.full(2, 9.3455853692711944e-8)
    y = jnp.full(2, -1.3751070916121869e-7)

    def objective(xx, yy, sep):
        return call(xx, yy, sep, 15499133.519658864, 6.6117332425490384e-9,
                    limb_c=.6101, absolute_tolerance=1e-4, relative_tolerance=1e-7).sum()

    evaluate = jax.value_and_grad(objective)
    mu, grad = evaluate(x, y, s)
    separate = [evaluate(x[i:i+1], y[i:i+1], s[i]) for i in range(2)]
    np.testing.assert_allclose(mu, sum(p[0] for p in separate), rtol=1e-7)
    np.testing.assert_allclose(grad, np.concatenate([p[1] for p in separate]), rtol=1e-5)
