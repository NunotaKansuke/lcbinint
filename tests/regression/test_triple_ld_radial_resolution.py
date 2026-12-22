"""LD radial resolution against tighter scalar differences.

References use the native value route at rtol=1e-9/1e-10 with central
h=1e-5,3e-6,1e-6. They are a different numerical derivative check, not
independent lens-engine certification. Raw step/tolerance studies are in
triple_component_completion_20261029/*-ld-disagreement-reference.json
and triple_ld_inner_precision_20261029/0945-ld-disagreement-reference.json.
"""
import numpy as np
import pytest
import lcbinint as lc

CASES = {940: {'epochs': [-1e-05, 0.0, 1e-05],
       'index': 1,
       'limb': 0.5,
       'params': {'alpha': -0.3120178496523116,
                  'ang': -1.181717300983814,
                  'q': 0.0006611429042828148,
                  'q2': 0.0046395981378236145,
                  'rho': 0.001,
                  's': 2.955117693649623,
                  'sep2': 1.3431020279379906,
                  't0': 0.4475777223551338,
                  'tE': 1.0,
                  'u0': 0.5326342554821512},
       'rtol': 0.001},
 1070: {'epochs': [-1e-05, 0.0, 1e-05],
        'index': 2,
        'limb': 1.0,
        'params': {'alpha': -0.05906734845791073,
                   'ang': 1.4377465377920817,
                   'q': 0.00013294697046209046,
                   'q2': 0.0005104111450999354,
                   'rho': 0.001,
                   's': 2.5012359395929527,
                   'sep2': 2.9341053763138,
                   't0': 2.101579634134624,
                   'tE': 1.0,
                   'u0': -0.12439386609457687},
        'rtol': 0.001}}
CASES[945] = dict(CASES[940], epochs=[-0.0003, 0., 0.0003],
                  params=dict(CASES[940]['params'], rho=0.03))
CASES[830] = {
    'epochs': [-1e-05, 0.0, 1e-05], 'limb': 1.0,
    'params': {
        't0': -0.5273748376839497, 'u0': -2.3680490494211806,
        'tE': 1.0, 'alpha': -1.7899219577976597,
        's': 2.7828068134389476, 'q': 0.000107144570220487,
        'q2': 0.00033739825502579593, 'sep2': 0.5883926340401363,
        'ang': 2.7608575169013916, 'rho': 0.001,
    },
}
CASES[1395] = {
    'epochs': [-0.0003, 0.0, 0.0003], 'limb': 0.5,
    'params': {
        't0': -1.0062416935938907, 'u0': -1.1222280083533476,
        'tE': 1.0, 'alpha': -2.3017109781284146,
        's': 1.9982415275937482, 'q': 0.0003050878794266921,
        'q2': 0.0003485681750324007, 'sep2': 0.9369862879664976,
        'ang': 1.5467907575708821, 'rho': 0.03,
    },
}
CASES[1515] = {
    'epochs': [-0.0003, 0.0, 0.0003], 'limb': 0.5,
    'params': {
        't0': 1.255882558436532, 'u0': 0.0035771612799303286,
        'tE': 1.0, 'alpha': 0.003671324967900347,
        's': 1.7918573818493355, 'q': 0.0010886471615905282,
        'q2': 0.0024460734995836874, 'sep2': 1.0400206072513902,
        'ang': 0.7776922930606145, 'rho': 0.03,
    },
}

REFERENCES = [(940,'alpha',-2.52720645),(940,'ang',-.3258105),
              (1070,'alpha',-12.1934985),(1070,'ang',-.04751065),
              (945,'alpha',-.02570795),(945,'ang',-.000918638)]

@pytest.mark.parametrize('case,parameter,reference',REFERENCES)
def test_ld_angular_tangent_has_sufficient_radial_resolution(case,parameter,reference):
    c=CASES[case]
    model=lc.LightCurve(lens='triple',param_type='vbm',ld_c=c['limb'],
        options=lc.Options(finite_source_tol=0.,finite_source_reltol=c['rtol']))
    result=model.magnification(c['epochs'],c['params'],with_gradient=True)
    assert np.all(result.status==0) and np.all(result.gradient_valid)
    value=result.gradients[c['index'],list(result.gradient_parameters).index(parameter)]
    assert abs(value-reference)/(1+abs(reference))<=1e-4


@pytest.mark.parametrize("case,rtol", [
    (1070, 1.e-5), (1070, 1.e-3), (830, 1.e-3), (1395, 1.e-3), (1515, 1.e-4),
])
def test_central_contact_angle_against_tighter_scalar_stencil(case, rtol):
    # At the central epoch the small angular derivative is particularly
    # sensitive to cancellation between neighbouring fold cells.
    c = CASES[case]
    params = c["params"]

    def curve(rtol):
        return lc.LightCurve(lens="triple", ld_c=c["limb"], options=lc.Options(
            coordinates="vbm", finite_source_tol=0., finite_source_reltol=rtol))

    result = curve(rtol)(c["epochs"], params, with_gradient=True)
    assert result.value_converged.all() and result.gradient_valid.all()
    derivative = result.gradients[1, result.gradient_parameters.index("alpha")]
    strict = curve(1.e-7)
    for h in (1.e-5, 3.e-6):
        def at(i):
            value = strict([0.], dict(params, alpha=params["alpha"] + i*h))
            assert value.value_converged.all()
            return value.magnifications[0]

        reference = (at(-2) - at(2) + 8*(at(1) - at(-1))) / (12*h)
        assert abs(derivative - reference) < 1.e-5


@pytest.mark.parametrize("transform", ["period", "epoch_shift"])
def test_ld_small_angular_tangents_preserve_geometry(transform):
    c = CASES[1070]
    times = np.asarray(c["epochs"])
    params = c["params"]
    model = lc.LightCurve(lens="triple", param_type="vbm", ld_c=c["limb"],
        options=lc.Options(finite_source_tol=0., finite_source_reltol=c["rtol"]))
    base = model.magnification(times, params, with_gradient=True)
    if transform == "period":
        other_times = times
        other_params = dict(params, alpha=params["alpha"] + 2*np.pi,
                            ang=params["ang"] + 2*np.pi)
    else:
        other_times = times + 7
        other_params = dict(params, t0=params["t0"] + 7)
    other = model.magnification(other_times, other_params, with_gradient=True)
    for result in (base, other):
        assert np.all(result.status == 0) and np.all(result.gradient_valid)
    assert np.max(abs(other.magnifications / base.magnifications - 1)) <= 1e-4
    assert np.max(abs(other.gradients-base.gradients)/(1+abs(base.gradients))) <= 1e-4


def test_ld_complex_chart_with_colliding_radii_converges():
    # Contact 992 previously exhausted the refinement budget in the primary frame.
    m1, m2 = 0.25350284924441585, 0.07802729524371255
    result = lc._native.triple_algebraic(
        [0j, 1.1566721240780071, -0.8784418027790832 - 0.6772023392958206j],
        [1 - m1 - m2, m1, m2], 0.8761125382125086 - 0.006269518094930038j,
        0.001, limb=0.5, with_gradient=True, atol=0.001, rtol=0.001,
        event_box_budget=8192,
    )
    assert result["support_complete"] and result["value_converged"] and result["gradient_valid"]
    # Independent MultiPoly uniform disks, integrated over linear limb darkening
    # with 128 Gauss-Legendre nodes (64-node value 34.91339081).
    assert abs(result["mu"] - 34.91336475) <= result["error_estimate"]
