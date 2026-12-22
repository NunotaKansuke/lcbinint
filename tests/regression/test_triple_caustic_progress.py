"""Extreme critical-loop progress and unfinished Newton duplicate regressions."""
import numpy as np
import pytest
import lcbinint as lc

# Independent 70-digit original-equation source-disk quadrature, retaining
# four distinct images at every sample; GL8/16 and 32/64 angular convergence.
CASES = [{'name': 'near_collinear_or_clustered-0400',
  'family': 'near_collinear_or_clustered',
  'params': {'t0': 0.0,
             'u0': 0.001,
             'tE': 1.0,
             'alpha': -2.3964942839961085,
             's': 0.01,
             'q': 1e-08,
             'q2': 1e-07,
             'sep2': 0.005,
             'ang': 0.0,
             'rho': 1e-05},
  'epochs': [-1.0, -0.2, 0.0, 0.2, 1.0],
  'limb': 0.0,
  'rtol': 0.001,
  'case': 400,
  'references': {'2': 1000.0125364924304}},
 {'name': 'near_collinear_or_clustered-0403',
  'family': 'near_collinear_or_clustered',
  'params': {'t0': 0.0,
             'u0': 0.001,
             'tE': 1.0,
             'alpha': 2.5380033324900486,
             's': 10.0,
             'q': 10000.0,
             'q2': 1e-07,
             'sep2': 10.00001,
             'ang': 3.141592643589793,
             'rho': 1e-05},
  'epochs': [-1.0, -0.2, 0.0, 0.2, 1.0],
  'limb': 0.0,
  'rtol': 0.0001,
  'case': 403,
  'references': {'2': 1080.357424046059}},
 {'name': 'near_collinear_or_clustered-0433',
  'family': 'near_collinear_or_clustered',
  'params': {'t0': 0.0,
             'u0': 0.001,
             'tE': 1.0,
             'alpha': 1.6963505531657619,
             's': 10.0,
             'q': 0.0001,
             'q2': 1e-07,
             'sep2': 17.0,
             'ang': 3.141592643589793,
             'rho': 1e-05},
  'epochs': [-1.0, -0.2, 0.0, 0.2, 1.0],
  'limb': 0.0,
  'rtol': 0.0001,
  'case': 433,
  'references': {'2': 503.58226085433597}},
 {'name': 'near_collinear_or_clustered-0460',
  'family': 'near_collinear_or_clustered',
  'params': {'t0': 0.0,
             'u0': 0.001,
             'tE': 1.0,
             'alpha': 0.5334661239777159,
             's': 0.01,
             'q': 1e-08,
             'q2': 100.0,
             'sep2': 0.005,
             'ang': 0.0,
             'rho': 1e-05},
  'epochs': [-1.0, -0.2, 0.0, 0.2, 1.0],
  'limb': 0.0,
  'rtol': 0.001,
  'case': 460,
  'references': {'2': 221.0130312641042}},
 {'name': 'near_collinear_or_clustered-0467',
  'family': 'near_collinear_or_clustered',
  'params': {'t0': 0.0,
             'u0': 0.1,
             'tE': 1.0,
             'alpha': -2.5094939170597206,
             's': 1.0,
             'q': 10000.0,
             'q2': 1e-07,
             'sep2': 1.001,
             'ang': 1e-10,
             'rho': 0.003},
  'epochs': [-1.0, -0.2, 0.0, 0.2, 1.0],
  'limb': 0.5,
  'rtol': 0.0001,
  'case': 467,
  'references': {'0': 1.3380319053259828,
                 '1': 4.544728459150133,
                 '2': 10.028003518559899,
                 '3': 4.556983837440612,
                 '4': 1.3381345438929093}},
 {'name': 'near_collinear_or_clustered-0484',
  'family': 'near_collinear_or_clustered',
  'params': {'t0': 0.0,
             'u0': 0.001,
             'tE': 1.0,
             'alpha': 2.3148921982993347,
             's': 100.0,
             'q': 1e-08,
             'q2': 0.01,
             'sep2': 50.0,
             'ang': 0.0,
             'rho': 1e-05},
  'epochs': [-1.0, -0.2, 0.0, 0.2, 1.0],
  'limb': 0.0,
  'rtol': 0.001,
  'case': 484,
  'references': {'2': 1149.4586146080644}},
 {'name': 'near_collinear_or_clustered-0515',
  'family': 'near_collinear_or_clustered',
  'params': {'t0': 0.0,
             'u0': 0.1,
             'tE': 1.0,
             'alpha': 2.399844737493482,
             's': 0.01,
             'q': 10000.0,
             'q2': 1e-07,
             'sep2': 0.01001,
             'ang': 1e-10,
             'rho': 1e-05},
  'epochs': [-1.0, -0.2, 0.0, 0.2, 1.0],
  'limb': 0.5,
  'rtol': 0.0001,
  'case': 515,
  'references': {'0': 1.3380949944868161,
                 '1': 4.555555600528158,
                 '2': 10.037461054330652,
                 '3': 4.555555496060232,
                 '4': 1.3380949901159684}}]

# Hex promotion exposed a duplicate that preserves both count and index.
CASES.append({'case': 1848,
 'epochs': [-1.0, -0.2, 0.0, 0.2, 1.0],
 'family': 'near-515',
 'limb': 0.0,
 'name': 'critical-progress-holdout-515-0',
 'params': {'alpha': -0.45834950099374794,
            'ang': -6.3601796963176e-12,
            'q': 10822.69862065665,
            'q2': 8.672217693889778e-08,
            'rho': 0.00010893355442672599,
            's': 0.01,
            'sep2': 0.01001,
            't0': 0.0,
            'tE': 1.0,
            'u0': 0.0065568600773687055},
 'references': {'2': 152.51974011677714},
 'rtol': 0.001})

def curve(c):
    return lc.LightCurve(lens="triple",param_type="vbm",ld_c=c["limb"],
        options=lc.Options(finite_source_tol=0.,finite_source_reltol=c["rtol"]))

@pytest.mark.parametrize("case",CASES,ids=lambda c:str(c["case"]))
@pytest.mark.parametrize("gradient",[False,True])
def test_critical_loop_values(case,gradient):
    m=curve(case)
    result=m.magnification(case["epochs"],case["params"],with_gradient=gradient)
    assert np.all(result.status==0)
    if gradient:
        assert np.all(result.gradient_valid)
        assert np.all(np.isfinite(result.gradients))
    for j,reference in case["references"].items():
        assert abs(result.magnifications[int(j)]/reference-1)<=case["rtol"]

@pytest.mark.parametrize("case_id", [467, 515])
@pytest.mark.parametrize("gradient", [False, True])
def test_dominant_companion_clearance_on_full_track(case_id, gradient):
    case = next(c for c in CASES if c["case"] == case_id)
    result = curve(case).info(case["epochs"], case["params"], with_gradient=gradient)
    assert result.value_converged.all()
    assert set(result.diagnostics["stop"]) == {"triple hexadecapole and certified caustic clearance"}
    if gradient:
        assert result.gradient_valid.all()
        assert np.isfinite(result.gradients).all()


@pytest.mark.parametrize("case",CASES,ids=lambda c:str(c["case"]))
def test_cold_and_retained_caustic_proof_agree(case):
    m=curve(case)
    cold=m.magnification(case["epochs"],case["params"],with_gradient=True)
    warm=m.magnification(case["epochs"],case["params"],with_gradient=True)
    assert np.all(cold.status==0) and np.all(warm.status==0)
    assert np.max(np.abs(warm.magnifications/cold.magnifications-1))<=case["rtol"]
    assert np.max(np.abs(warm.gradients-cold.gradients)/(1+np.abs(cold.gradients)))<=1e-4

# Positive-radius default queries retain finite-source radius dependence.
# Independent references also cover cases previously accepted as point sources.
HEX_REFERENCES = [(403, 't0', -1028197.9808499109),
 (403, 'u0', -552515.4778095641),
 (403, 'tE', 0.0),
 (403, 'alpha', -1028.197980849911),
 (403, 'rho', 3160.704967140111),
 (403, 's', -53.71623451450333),
 (403, 'q', 0.052787502424150555),
 (403, 'sep2', -1.2667956715124565e-08),
 (403, 'q2', 2.5658960961666857),
 (403, 'ang', -2.584023990471834e-07),
 (467, 't0', -0.20550085096103518),
 (467, 'u0', -99.44995071985704),
 (467, 'tE', 0.0),
 (467, 'alpha', -0.020550085096103565),
 (467, 'rho', 0.6881610658891816),
 (467, 's', -0.003493554741758948),
 (467, 'q', 1.0383055300210024e-06),
 (467, 'sep2', -5.891229735073395e-10),
 (467, 'q2', -5.442569140658059e-06),
 (467, 'ang', 8.023576687325873e-10),
 (484, 't0', -205035.07111851458),
 (484, 'u0', -1311856.0803409433),
 (484, 'tE', 0.0),
 (484, 'alpha', -205.0350711185146),
 (484, 'rho', 3845.3231631913427),
 (484, 's', -0.008263432199622906),
 (484, 'q', -82618715.15187919),
 (484, 'sep2', -3.2494109413223518),
 (484, 'q2', 15588.174655199777),
 (484, 'ang', 206.07434180590295)]

FINITE_RADIUS_REFERENCES = [(400, 't0', -0.3676591309031182),
 (400, 'u0', -1000036.4493604209),
 (400, 'tE', 0.0),
 (400, 'alpha', -0.0003676591309031182),
 (400, 'rho', 2500.185908509485),
 (400, 's', 7.111081756119779e-06),
 (400, 'q', 2.374967627885453),
 (400, 'sep2', -0.06778906931771272),
 (400, 'q2', -3390.0465077457848),
 (400, 'ang', 0.00036760067302662867),
 (433, 't0', 15806.602614639645),
 (433, 'u0', -253114.2571684074),
 (433, 'tE', 0.0),
 (433, 'alpha', 15.806602614639646),
 (433, 'rho', 318.8947948487861),
 (433, 's', -25.584068199391528),
 (433, 'q', -2504675.5195082417),
 (433, 'sep2', 9.020477652906045e-05),
 (433, 'q2', -15288.019924866645),
 (433, 'ang', -0.0001028262086479039),
 (460, 't0', 46016.892944468564),
 (460, 'u0', 16381.275995694292),
 (460, 'tE', 0.0),
 (460, 'alpha', 46.016892944468566),
 (460, 'rho', 26.988970108204114),
 (460, 's', 0.0004747814605597588),
 (460, 'q', 477.13285302536343),
 (460, 'sep2', -47478.20795834935),
 (460, 'q2', -0.023504810455218135),
 (460, 'ang', -46.01689386480402),
 (515, 't0', 3.5320794675095032e-06),
 (515, 'u0', -99.62616941964967),
 (515, 'tE', 0.0),
 (515, 'alpha', 3.5320794675095033e-07),
 (515, 'rho', 0.0023085445104083766),
 (515, 's', 9.822053038770092e-06),
 (515, 'q', -3.70530067789393e-12),
 (515, 'sep2', 6.729852320820453e-10),
 (515, 'q2', 7.402398807702044e-08),
 (515, 'ang', 7.351902727746382e-12)]

@pytest.mark.parametrize("case_id,name,reference",HEX_REFERENCES+FINITE_RADIUS_REFERENCES)
def test_hex_tangents_against_independent_disk_differences(case_id,name,reference):
    case=next(c for c in CASES if c["case"]==case_id)
    result=curve(case).magnification([0.],case["params"],with_gradient=True)
    assert result.status.tolist()==[0] and np.all(result.gradient_valid)
    column=list(result.gradient_parameters).index(name)
    assert abs(result.gradients[0,column]-reference)/(1+abs(reference))<=1e-4
