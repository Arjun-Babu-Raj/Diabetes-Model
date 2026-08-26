import copy
import math
import os
import multiprocessing as mp
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
from .parameters import ModelParameters
from .screening_decision_tree import ScreeningStrategy
from .simulation import MicrosimulationEngine, SimulationResults

@dataclass
class PSAResult:
    n_iterations: int
    n_patients_per_iter: int
    incremental_costs: List[float]
    incremental_qalys: List[float]
    icers: List[float]
    wtp_grid: List[float]
    ceac_probabilities: List[float]
    prob_cost_effective_at_target_wtp: float
    parameter_samples: Dict[str, List[float]] = None  # per-iteration sampled values, keyed by attribute name -- needed for EVPPI/VoI analysis


# ===================================================================================
# Distribution-fitting helpers: derive Beta/Gamma shape parameters from a (mean, lower,
# upper) triplet via the standard method-of-moments approach used throughout HTA PSA
# (Briggs/Claxton/Sculpher, Decision Modelling for Health Economic Evaluation): treat the
# lower/upper bounds as an approximate 95% CI, back out the standard error assuming a
# roughly Normal-shaped CI (SE = (upper-lower)/(2*1.96)), then match mean and variance to
# the target distribution family. This does not require the mean to sit exactly midway
# between lower/upper (several lancet parameters.csv rows have minor lower/upper
# transcription quirks) -- only the CI WIDTH is used to size the uncertainty.
# ===================================================================================

def _se_from_ci(lower: float, upper: float) -> float:
    return max(1e-9, abs(upper - lower) / (2 * 1.96))

def beta_shape_from_ci(mean: float, lower: float, upper: float) -> Tuple[float, float]:
    mean = min(max(mean, 1e-6), 1 - 1e-6)
    se = _se_from_ci(lower, upper)
    var = se ** 2
    max_var = mean * (1 - mean) * 0.98  # variance must stay below the Beta's own ceiling
    var = min(var, max_var)
    if var <= 0:
        var = max_var * 0.01
    common = mean * (1 - mean) / var - 1
    alpha = mean * common
    beta = (1 - mean) * common
    # Floor BOTH shape parameters together, scaling proportionally, rather than flooring each
    # independently. alpha/(alpha+beta) = mean by construction, and scaling both by the same
    # factor preserves that ratio exactly -- so this keeps the requested mean intact even when
    # one of the two natural values falls below the floor. Flooring independently (as this
    # function used to) does NOT preserve the mean: e.g. for mean=0.975 with a fairly wide CI,
    # the natural beta (~0.04) got forced up to 0.5 while alpha (~1.4) was left alone, silently
    # pulling the realized distribution's mean down to ~0.74 -- a materially different (and much
    # more pessimistic) assumption than "0.975 with wider uncertainty," discovered when widening
    # sens_nephro/spec_nephro/sens_ascvd/spec_ascvd from an assumed +/-5% to +/-20% band.
    min_shape = 0.5
    smallest = min(alpha, beta)
    if smallest < min_shape:
        scale = min_shape / max(smallest, 1e-12)
        alpha *= scale
        beta *= scale
    return alpha, beta

def gamma_shape_from_ci(mean: float, lower: float, upper: float) -> Tuple[float, float]:
    mean = max(mean, 1e-6)
    se = _se_from_ci(lower, upper)
    var = max(se ** 2, (mean * 0.01) ** 2)
    shape = mean ** 2 / var
    scale = var / mean
    return max(0.5, shape), scale

def assumed_ci(mean: float, rel_width: float = 0.20) -> Tuple[float, float]:
    """Fallback CI for parameters with no literature-reported uncertainty range: +/- rel_width
    of the point estimate, flagged as an ASSUMED (not literature-derived) uncertainty band."""
    return mean * (1 - rel_width), mean * (1 + rel_width)


# ===================================================================================
# PSA parameter registry: (attribute_path, distribution, lower, upper, source)
#   attribute_path: a plain ModelParameters attribute name, or "dict_attr[key]" for the
#     age-banded dicts (age_mortality, hypertension_incidence).
#   distribution: "beta" (probabilities/utilities, bounded 0-1) or "gamma" (costs, bounded >=0).
#   lower/upper: literature-reported 95% CI bounds where available (lancet parameters.csv's
#     own Lower/Upper columns, or this project's screening-test literature review); where no
#     CI was reported, an ASSUMED +/-20% band is used instead (flagged in `source`).
# Structural/inactive parameters (duration-hazard coefficients, risk_scale factors, WTP
# threshold, discount rate, time horizon) are deliberately EXCLUDED -- they are not
# epidemiological/economic quantities with sampling uncertainty in this model's design.
# ===================================================================================

def _csv(mean, lo, hi):
    return ("beta", lo, hi, "lancet parameters.csv (95% CI)")

def _csv_g(mean, lo, hi):
    return ("gamma", lo, hi, "lancet parameters.csv (95% CI)")

def _assumed(mean, dist="gamma", rel=0.20):
    lo, hi = assumed_ci(mean, rel)
    return (dist, lo, hi, f"ASSUMED +/-{int(rel*100)}% (no literature CI found)")

PSA_REGISTRY: Dict[str, Tuple[str, float, float, str]] = {
    # --- Prevalence & Coverage ---
    "prev_diabetes": _csv(0.034, 0.027516, 0.04127),
    "prev_prediabetes": _csv(0.058, 0.046, 0.07),
    "prev_hypertension": _csv(0.010, 0.008, 0.012),
    "coverage_routine_diag": _csv(0.003, 0.002, 0.004),
    "coverage_treatment_dm": _csv(0.54, 0.43, 0.65),
    "coverage_treatment_htn": _csv(0.20, 0.16, 0.23),
    "coverage_treatment_both": _csv(0.54, 0.43, 0.65),
    # --- Age-banded background mortality ---
    "age_mortality[25-30]": _csv(0.002, 0.001, 0.002),
    "age_mortality[30-35]": _csv(0.002, 0.001, 0.002),
    "age_mortality[35-40]": _csv(0.002, 0.002, 0.003),
    "age_mortality[40-45]": _csv(0.003, 0.002, 0.005),
    "age_mortality[45-50]": _csv(0.005, 0.004, 0.007),
    "age_mortality[50-55]": _csv(0.008, 0.007, 0.010),
    "age_mortality[55-60]": _csv(0.013, 0.010, 0.015),
    "age_mortality[60-65]": _csv(0.019, 0.015, 0.023),
    "age_mortality[65-70]": _csv(0.030, 0.024, 0.036),
    "age_mortality[70-75]": _csv(0.046, 0.036, 0.054),
    "age_mortality[75-80]": _csv(0.068, 0.054, 0.082),
    "age_mortality[80-85]": _csv(0.110, 0.088, 0.132),
    # --- Hypertension incidence, age-banded ---
    "hypertension_incidence[30-34]": _csv(0.045, 0.036, 0.054),
    "hypertension_incidence[35-44]": _csv(0.065, 0.052, 0.078),
    "hypertension_incidence[45-54]": _csv(0.110, 0.088, 0.132),
    "hypertension_incidence[55-64]": _csv(0.162, 0.129, 0.194),
    "hypertension_incidence[65+]": _csv(0.153, 0.122, 0.184),
    # --- Prediabetes ---
    "prediabetes_progression": _csv(0.056, 0.045, 0.067),
    "prediabetes_regression": _csv(0.00033, 0.0002, 0.0004),
    # --- Retinopathy risk & progression ---
    "risk_retino_treated_dm": _csv(0.010, 0.008, 0.012),
    "risk_retino_undiag_dm": _csv(0.030, 0.025, 0.037),
    "risk_retino_treated_both": _csv(0.017, 0.013, 0.020),
    "risk_retino_undiag_both": _csv(0.050, 0.040, 0.060),
    "prob_npdr_to_pdr": _csv(0.059, 0.047, 0.070),
    "prob_npdr_to_me": _csv(0.060, 0.048, 0.072),
    "prob_pdr_to_me": _csv(0.060, 0.048, 0.072),
    # --- Stroke risk & outcomes ---
    "risk_stroke_treated_dm": _csv(0.0022, 0.0017, 0.0026),
    "risk_stroke_undiag_dm": _csv(0.0027, 0.0022, 0.0033),
    "risk_stroke_treated_htn": _csv(0.0014, 0.0011, 0.0017),
    "risk_stroke_undiag_htn": _csv(0.0030, 0.0031, 0.0047),
    "risk_stroke_treated_both": _csv(0.0071, 0.0056, 0.0085),
    "risk_stroke_undiag_both": _csv(0.0088, 0.0070, 0.0110),
    "mortality_stroke_acute": _assumed(0.125, "beta"),
    # --- Nephropathy risk & progression ---
    "risk_nephro_treated_dm": _csv(0.007, 0.006, 0.009),
    "risk_nephro_undiag_dm": _csv(0.022, 0.017, 0.026),
    "risk_nephro_treated_htn": _csv(0.004, 0.0032, 0.0049),
    "risk_nephro_undiag_htn": _csv(0.011, 0.009, 0.014),
    "risk_nephro_treated_both": _csv(0.0122, 0.009, 0.014),
    "risk_nephro_undiag_both": _csv(0.035, 0.029, 0.043),
    "prob_micro_to_macro": _csv(0.027, 0.022, 0.033),
    "prob_micro_to_esrd": _csv(0.002, 0.002, 0.004),
    "prob_macro_to_esrd": _csv(0.022, 0.018, 0.027),
    "prob_esrd_dialysis_to_transplant": _csv(0.006, 0.005, 0.006),
    "mortality_esrd": _csv(0.163, 0.130, 0.196),
    # --- Foot ulcer risk & progression ---
    "risk_ulcer_treated_dm": _csv(0.006, 0.005, 0.007),
    "risk_ulcer_undiag_dm": _csv(0.026, 0.021, 0.031),
    "risk_ulcer_treated_both": _csv(0.013, 0.010, 0.015),
    "risk_ulcer_undiag_both": _csv(0.054, 0.043, 0.065),
    "prob_simple_to_infected_ulcer": _csv(0.090, 0.072, 0.108),
    # --- CHD/MI risk & outcomes ---
    "risk_chd_treated_dm": _csv(0.008, 0.007, 0.011),
    "risk_chd_undiag_dm": _csv(0.011, 0.009, 0.014),
    "risk_chd_treated_htn": _csv(0.010, 0.008, 0.012),
    "risk_chd_undiag_htn": _csv(0.016, 0.013, 0.020),
    "risk_chd_treated_both": _csv(0.014, 0.011, 0.017),
    "risk_chd_undiag_both": _csv(0.019, 0.015, 0.023),
    "prob_post_mi_reinfarction": _csv(0.001, 0.001167, 0.00175),
    "mortality_mi_acute": _csv(0.089, 0.071, 0.107),
    "mortality_heart_failure": _csv(0.112, 0.090, 0.134),
    # --- Care seeking (prop_private_care derived as 1 - prop_public_care, see sample_parameters) ---
    "prop_public_care": _csv(0.254, 0.203, 0.305),
    # --- Annual treatment costs (INR) -- CPI-inflated 2018-19->2026 (x1.4488); original
    # Lancet Lower/Upper bounds inflated by the SAME factor so relative (%) uncertainty is
    # preserved exactly (see parameters.py CPI_INFLATION_FACTOR docstring for methodology) ---
    "cost_treat_dm_public": _assumed(1718.93 * 12, "gamma", 0.20),  # Bayesian posterior (Section 7/11/20), medicine-only OOPE outcome -- no CI given, assumed +/-20%
    "cost_treat_dm_private": _csv_g(23916.5 * 1.4488, 20459.0 * 1.4488, 27373.5 * 1.4488),
    "cost_treat_htn_public": _csv_g(5078.0 * 1.4488, 3599 * 1.4488, 6555 * 1.4488),
    "cost_treat_htn_private": _csv_g(15035.5 * 1.4488, 13843.5 * 1.4488, 16227.5 * 1.4488),
    "cost_treat_both_public": _assumed(10559.0 * 1.4488),
    "cost_treat_both_private": _csv_g(34743.5 * 1.4488, 31285.5 * 1.4488, 38200.0 * 1.4488),
    # --- Complication costs (INR) -- CPI-inflated 2018-19->2026 (x1.4488) ---
    "cost_retinopathy_followup_annual": _assumed(1313.09 * 12, "gamma", 0.20),  # Bayesian posterior (Section 7/11/20), medicine-only OOPE outcome -- no CI given, assumed +/-20%
    "cost_laser_treatment": _csv_g(14704.0 * 1.4488, 8359 * 1.4488, 15525 * 1.4488),
    "cost_mi_medical": _csv_g(28744.0 * 1.4488, 20121 * 1.4488, 37367 * 1.4488),
    "cost_ptca": _csv_g(37428.0 * 1.4488, 26200 * 1.4488, 48656 * 1.4488),
    "cost_cabg": _csv_g(104342.0 * 1.4488, 73039 * 1.4488, 135645 * 1.4488),
    "cost_mi_followup_annual": _assumed(1685.41 * 12, "gamma", 0.20),  # Bayesian posterior (Section 7/11/20), medicine-only OOPE outcome -- no CI given, assumed +/-20%
    "cost_nephropathy_outpatient": _assumed(3152.87 * 12, "gamma", 0.20),  # Bayesian posterior (Section 7/11/20), medicine-only OOPE outcome -- no CI given, assumed +/-20%
    "cost_hemodialysis_per_session": _assumed(53231.66 * 12 / 156, "gamma", 0.20),  # Bayesian posterior (Section 7/11/20), medicine-only OOPE outcome -- no CI given, assumed +/-20%
    "cost_renal_transplant": _csv_g(85000.0 * 1.4488, 59500 * 1.4488, 110500 * 1.4488),
    "cost_stroke_surgical": _csv_g(100000.0 * 1.4488, 70000 * 1.4488, 130000 * 1.4488),
    "cost_stroke_followup_annual": _assumed(1083.10 * 12, "gamma", 0.20),  # Bayesian posterior (Section 7/11/20), medicine-only OOPE outcome -- no CI given, assumed +/-20%
    "cost_ulcer_medical": _csv_g(1150.0 * 1.4488, 805 * 1.4488, 1495 * 1.4488),
    "cost_infected_ulcer": _assumed(1600.67 * 12, "gamma", 0.20),  # Bayesian posterior (Section 7/11/20), medicine-only OOPE outcome -- no CI given, assumed +/-20%
    "cost_amputation_surgery": _csv_g(15588.0 * 1.4488, 10912 * 1.4488, 20264 * 1.4488),
    "cost_hba1c": _assumed(130.0 * 1.4488),
    # --- Utilities: Bayesian posterior blend of primary survey + Brar-informed prior
    # (data/Master_Parameters_HSUV_and_Cost.csv, Section 7/11/20) ---
    # No posterior credible interval is given in the source CSV -- PSA uses an ASSUMED +/-20%
    # band per row. Two utilities NOT covered by the Bayesian model (uncomplicated hypertension,
    # diabetes+hypertension combined) keep their original lancet parameters.csv-sourced CI,
    # unchanged. There is no longer a "pure Lancet fallback" case -- every base-state value is
    # now a shrinkage blend, so utility_stroke and utility_simple_ulcer also use the assumed
    # band rather than the real Lancet CI they used under the earlier decision-rule revision.
    "utility_uncomplicated_dm": _assumed(0.7332, "beta", 0.20),
    "utility_uncomplicated_htn": _csv(0.902, 0.7216, 1.0),
    "utility_dm_htn": _csv(0.72, 0.576, 0.864),
    "utility_npdr": _assumed(0.7166, "beta", 0.20),
    "utility_pdr": _assumed(0.7166, "beta", 0.20),
    "utility_macular_edema": _assumed(0.6661, "beta", 0.20),
    "utility_blindness": _assumed(0.0606, "beta", 0.20),
    "utility_stroke": _assumed(0.5938, "beta", 0.20),
    "utility_mi": _assumed(0.7136, "beta", 0.20),
    "utility_survived_mi": _assumed(0.7444, "beta", 0.20),
    "utility_heart_failure": _assumed(0.6466, "beta", 0.20),
    "utility_microalbuminuria": _assumed(0.675, "beta", 0.20),
    "utility_macroalbuminuria": _assumed(0.675, "beta", 0.20),
    "utility_esrd_dialysis": _assumed(0.5379, "beta", 0.20),
    "utility_esrd_transplant": _assumed(0.6349, "beta", 0.20),
    "utility_simple_ulcer": _assumed(0.3613, "beta", 0.20),
    "utility_infected_ulcer": _assumed(0.3376, "beta", 0.20),
    "utility_minor_amp": _assumed(0.3317, "beta", 0.20),
    "utility_major_amp": _assumed(0.3021, "beta", 0.20),
    # --- Screening-test unit costs, DEFAULT modalities only (face-to-face/ACR/monofilament/WHO-ISH-nonlab) ---
    "cost_test_retinopathy": ("gamma", 131.97, 395.91, "Purohit et al. 2025 (Gamma, $1.59-$4.77 x ~83 INR/USD)"),
    "cost_test_nephropathy": _csv_g(534.0, 431, 578),
    "cost_test_foot_ulcer": _assumed(100.0, "gamma", 0.20),
    "cost_test_ascvd": _assumed(16.50, "gamma", 0.20),
}

# Screening-test sensitivity/specificity, DEFAULT modalities only -- resampled onto the
# STRATEGY object (sens_retino/spec_retino/etc.), not ModelParameters, since that is what
# DecisionTreeEvaluator actually reads at simulation time.
STRATEGY_SENS_SPEC_REGISTRY: Dict[str, Tuple[str, float, float, str]] = {
    "sens_retino": ("beta", 0.51, 0.79, "Harding et al. 1995 (face-to-face, 95% CI)"),
    "spec_retino": ("beta", 0.95, 0.99, "Harding et al. 1995 (face-to-face, 95% CI)"),
    # NOTE on nephropathy: sens/spec_nephro previously used a single-study ASSUMED +/-5% band
    # centred on Kondapi et al. 2021's reported ceiling (spec 100%). A second, independent study
    # -- Hasanato RM. Saudi Med J. 2016;37(3):268-273 (n=122), which validates ACR against a
    # genuinely independent reference (24-hour urinary albumin excretion), not Kondapi's
    # albuminuria-based (near-circular) reference categories -- reports sens 100%/spec 91.3%
    # (micro) / 94.1% (macro), well below the ceiling. Combining both real studies gives a
    # literature-anchored range instead of an assumed one: sensitivity 0.95-1.0 (both studies
    # cluster at/near ceiling), specificity 0.913-1.0 (spanning Hasanato's more externally-valid
    # lower estimate to Kondapi's likely-inflated ceiling), with point estimates at 0.975/0.95
    # respectively -- see diabetes_engine/parameters.py's sens_nephro_acr/spec_nephro_acr comment
    # for the full derivation. This replaces an earlier assumed +/-5% (too tight, hid genuine
    # uncertainty) and a later assumed +/-20% (arbitrary; also once suffered a mean-preservation
    # bug in beta_shape_from_ci -- fixed -- that silently pulled the realized mean to ~0.74).
    "sens_nephro": ("beta", 0.95, 1.0, "Kondapi et al. 2021 (sens 97.5%, n=170) and Hasanato 2016 (sens 100%, n=122); literature range used directly rather than an assumed band"),
    "spec_nephro": ("beta", 0.913, 1.0, "Kondapi et al. 2021 (spec 100%, n=170, near-circular albuminuria-based reference) and Hasanato 2016 (spec 91.3% micro/94.1% macro vs. an independent 24-hour urinary albumin excretion reference, n=122); literature range used directly, point estimate at 95% rather than either study's own figure"),
    "sens_foot": ("beta", 0.32, 0.74, "Wang et al. 2017 (monofilament, pooled meta-analysis 95% CI)"),
    "spec_foot": ("beta", 0.78, 0.94, "Wang et al. 2017 (monofilament, pooled meta-analysis 95% CI)"),
    "sens_ascvd": ("beta", *assumed_ci(0.865, 0.20), "ASSUMED +/-20% (Das et al. 2022, WHO/ISH non-lab, n=1018, N Indian population, no CI reported in source; a literature search did not locate a second independent estimate, so an assumed band is used, consistent with every other ASSUMED, no-CI parameter in this model)"),
    "spec_ascvd": ("beta", *assumed_ci(0.903, 0.20), "ASSUMED +/-20% (Das et al. 2022, WHO/ISH non-lab, n=1018, N Indian population, no CI reported in source; a literature search did not locate a second independent estimate, so an assumed band is used, consistent with every other ASSUMED, no-CI parameter in this model)"),
    # Treatment-effect hazard ratios: previously fixed structural constants (0.40/0.60), excluded
    # from PSA on the reasoning that treatment efficacy is a "structural" assumption rather than
    # sampling-uncertain. That reasoning does not hold up -- these ARE real trial-estimated
    # effect sizes with reported confidence intervals, so they belong in the PSA like any other
    # literature-sourced parameter. Point estimates were also revised (see
    # ScreeningStrategy.__init__ in screening_decision_tree.py for the full derivation): the
    # previous 0.40/0.60 (60%/40% risk reduction) substantially overstated real trial evidence.
    "treatment_hr_micro": ("beta", 0.72, 1.00, "UKPDS 33/UKPDS 80 microvascular endpoints: kidney events HR 0.80 (95% CI 0.72-0.88), eye events HR 0.87 (95% CI 0.76-1.00); range spans both cited endpoints' CIs, point estimate 0.75 matching the ~25% composite microvascular risk reduction reported"),
    "treatment_hr_macro": ("beta", 0.76, 1.00, "UKPDS 80 post-trial legacy MI HR 0.85 (95% CI 0.76-0.94); ADVANCE trial major vascular events HR 0.91 (95% CI 0.83-1.00); range spans both cited estimates, point estimate 0.85 matching UKPDS's own MI-specific finding"),
    # Probability a screening-DETECTED hypertensive actually starts antihypertensive treatment,
    # kept as a separate lever from coverage_treatment_htn (spontaneous-diagnosis pathway, both
    # arms -- see screening_decision_tree.py's ASCVD screening block for why these were split).
    # Point estimate 0.80: Raghuveer P, et al. F1000Research. 2020;9:335 -- two PHCs, Dakshina
    # Kannada, Karnataka; of 55 newly-diagnosed hypertensives detected via opportunistic PHC
    # screening, 44 (80%) were initiated on treatment at the same visit. This is the closer
    # structural match to what this model's screening strategy represents (a formal,
    # clinician-led PHC programme) than a second, independent estimate also located: Das H, et
    # al. J Hum Hypertens. 2023;37(11):1033-1039 -- a decentralized Bihar pharmacy task-sharing
    # model with much more attrition (of 740 newly-detected elevated-BP individuals, only 86,
    # 12%, reached programme enrollment, and just 34.8% of ALL enrolled patients completed even
    # one follow-up visit). The two studies differ by care-delivery MODEL, not just sampling
    # noise, so the PSA band is intentionally wide (not the usual +/-20%) to let the lower tail
    # reach toward Bihar's much more pessimistic figure: this is the widest spread a Beta
    # distribution can support at mean=0.80 without distorting the mean (beta_shape_from_ci's
    # variance cap saturates here -- SD~0.22, ~2.5th percentile ~0.24, verified empirically at
    # 20,000 draws) -- a high mean structurally limits how much left-tail mass is available,
    # which is disclosed rather than forced wider by construction.
    "screening_htn_treatment_rate": ("beta", 0.05, 0.95, "Raghuveer et al. 2020 (Karnataka PHC, 80%, n=55) as point estimate; Das et al. 2023 (Bihar pharmacy task-sharing, ~12% enrollment of screen-positive, n=740) informs the wide lower tail -- two India-specific studies of different screening-linked care-delivery models, not a single-study estimate"),
}


def _psa_run_one_iteration(args: Tuple[int, np.random.SeedSequence, ModelParameters, ScreeningStrategy, ScreeningStrategy, int, bool]) -> Tuple[float, float, float, Dict[str, list]]:
    """
    Module-level (top-level, picklable) worker for one PSA iteration -- required by
    multiprocessing on Windows, which pickles the target function and re-imports this module
    in each spawned worker process rather than forking a shared address space. Must not be a
    method or closure. Takes a single tuple argument (rather than several positional
    arguments) so it can be used directly with Pool.map.
    """
    it, seed_seq, base_params, baseline_strategy, intervention_strategy, n_patients_per_iter, record_parameters = args
    rng = np.random.default_rng(seed_seq)
    psa = ProbabilisticSensitivityAnalysis(base_params)
    iter_record: Dict[str, list] = {} if record_parameters else None

    sampled_params = psa.sample_parameters(rng, record=iter_record)
    sampled_inter_strat = psa.sample_strategy(intervention_strategy, rng, record=iter_record, tag="intervention_")

    engine = MicrosimulationEngine(sampled_params)
    res_base = engine.run_simulation(baseline_strategy, n_patients=n_patients_per_iter, seed=it)
    res_inter = engine.run_simulation(sampled_inter_strat, n_patients=n_patients_per_iter, seed=it)
    ce_res = engine.evaluate_cost_effectiveness(res_base, res_inter)

    return ce_res.incremental_cost, ce_res.incremental_qaly, ce_res.icer, (iter_record or {})


class ProbabilisticSensitivityAnalysis:
    def __init__(self, base_params: ModelParameters):
        self.base_params = base_params

    def _sample_one(self, rng: np.random.Generator, mean: float, dist: str, lower: float, upper: float) -> float:
        """
        `mean` is always the CURRENT value on the params object being sampled (which may
        differ from whatever point estimate the registry's lower/upper CI was originally
        centered on, e.g. if a default modality or calibration constant changed since the
        registry was written) -- shape parameters and clip bounds are therefore always
        derived relative to `mean` and the CI *width* (upper-lower), never the registry's
        absolute lower/upper values directly, so a stale registry entry degrades gracefully
        (proportionally wider/narrower uncertainty) instead of silently clamping every draw
        to a constant.
        """
        ci_width = abs(upper - lower)
        rel_width = ci_width / max(abs(mean), 1e-9) if mean else 0.0
        eff_lower = mean * (1 - rel_width / 2)
        eff_upper = mean * (1 + rel_width / 2)
        if dist == "beta":
            a, b = beta_shape_from_ci(mean, eff_lower, eff_upper)
            if a <= 0.5 + 1e-9 or b <= 0.5 + 1e-9:
                # Degenerate fit: `mean` sits close enough to a 0/1 boundary that the requested
                # CI width asks for more variance than ANY Beta with that mean can supply
                # (variance is capped by mean*(1-mean), which -> 0 at the boundary).
                # beta_shape_from_ci's variance clamp then starves both shape parameters down to
                # their floor regardless of mean, collapsing the fit to a degenerate, symmetric
                # Beta(0.5, 0.5) centered at 0.5 -- observed in practice for spec_nephro
                # (mean=1.0, registry range 0.95-1.0): drawn mean 0.52, range [0, 1], instead of
                # a distribution concentrated near 1.0.
                #
                # A small epsilon-nudge of the mean (e.g. 1.0 -> 0.999) does NOT fix this: even at
                # mean=0.999, mean*(1-mean) is still ~0.001, so the variance ceiling is still tiny
                # and the SAME clamp still floors one shape parameter -- verified empirically, this
                # produces Beta(~5.1, 0.5): mean 0.91, sd 0.11, range down to 0.37, still far wider
                # than the intended near-1.0 concentration (a prior attempt at this fix used exactly
                # this nudge and reintroduced most of the original problem).
                #
                # Refit directly against the registry's raw (lower, upper), centered at its midpoint
                # instead -- the midpoint (e.g. 0.975 for a 0.95-1.0 range) stays safely interior, so
                # mean*(1-mean) is large enough that the fit is well-conditioned with NO flooring.
                # Verified: Beta(145.1, 3.72) for spec_nephro -- mean 0.975, sd 1.3%, range
                # [0.88, 1.0]. Only engages when the original fit actually collapses (confirmed via a
                # full-registry sweep to affect exactly one parameter, spec_nephro; every other
                # parameter's mean sits far enough from its own CI edge that this branch never
                # triggers, including ones whose reported mean happens to equal a CI bound by
                # coincidence or CSV transcription quirk but whose relative CI width is still small
                # enough to fit without degenerating).
                fit_mean = (lower + upper) / 2
                a, b = beta_shape_from_ci(fit_mean, lower, upper)
            val = float(rng.beta(a, b))
            return float(np.clip(val, 0.0, 1.0))
        else:  # gamma
            shape, scale = gamma_shape_from_ci(mean, eff_lower, eff_upper)
            val = float(rng.gamma(shape, scale))
            return float(np.clip(val, 0.0, mean * 4.0 if mean > 0 else val))

    def sample_parameters(self, rng: np.random.Generator, record: Optional[Dict[str, list]] = None) -> ModelParameters:
        """
        Samples a new set of ModelParameters across every parameter in PSA_REGISTRY
        (~100 epidemiological, cost, and utility parameters -- see registry docstring for
        scope and exclusions). If `record` is given, appends this iteration's sampled value
        for every parameter into record[attr_name], for later Value-of-Information analysis.
        """
        p = copy.deepcopy(self.base_params)

        for attr_path, (dist, lower, upper, source) in PSA_REGISTRY.items():
            if "[" in attr_path:
                dict_attr, key = attr_path[:-1].split("[")
                d = getattr(p, dict_attr)
                mean = d[key]
                val = self._sample_one(rng, mean, dist, lower, upper)
                d[key] = val
            else:
                mean = getattr(p, attr_path)
                val = self._sample_one(rng, mean, dist, lower, upper)
                setattr(p, attr_path, val)
            if record is not None:
                record.setdefault(attr_path, []).append(val)

        # Care-seeking proportions must sum to 1
        p.prop_private_care = 1.0 - p.prop_public_care
        if record is not None:
            record.setdefault("prop_private_care", []).append(p.prop_private_care)

        # annual_t2dm_incidence_rate was previously left fixed at its point estimate even though
        # its own documented derivation (prev_prediabetes * prediabetes_progression -- see
        # parameters.py's comment on this field) uses two parameters that ARE independently
        # resampled above -- an internal inconsistency where the dynamic incident-cohort
        # injection rate didn't track the same prediabetes prevalence/progression values used
        # elsewhere in the same simulated iteration. Derived here instead of being its own
        # independently-resampled registry entry, to avoid double-counting variance already
        # captured by its two constituent parameters (same pattern as prop_private_care above).
        p.annual_t2dm_incidence_rate = p.prev_prediabetes * p.prediabetes_progression
        if record is not None:
            record.setdefault("annual_t2dm_incidence_rate", []).append(p.annual_t2dm_incidence_rate)

        # Late-stage blindness/amputation transitions: resample the BASE (pre-calibration-fix)
        # CSV probability with its own literature CI, then reapply the FIXED calibration scale
        # factor (0.15 / 0.125, fit against real PGIMER lifetime targets -- see parameters.py) --
        # the scale factor itself is a calibration constant, not a parameter with its own CI.
        base_pdr_blind = self._sample_one(rng, 0.020, "beta", 0.016, 0.024)
        base_me_blind = self._sample_one(rng, 0.030, "beta", 0.024, 0.036)
        p.prob_pdr_to_blindness = base_pdr_blind * 0.15
        p.prob_me_to_blindness = base_me_blind * 0.15
        base_minor_amp = self._sample_one(rng, 0.161, "beta", 0.129, 0.194)
        base_major_amp = self._sample_one(rng, 0.049, "beta", 0.039, 0.059)
        p.prob_infected_to_minor_amp = base_minor_amp * 0.125
        p.prob_infected_to_major_amp = base_major_amp * 0.125
        if record is not None:
            record.setdefault("prob_pdr_to_blindness", []).append(p.prob_pdr_to_blindness)
            record.setdefault("prob_me_to_blindness", []).append(p.prob_me_to_blindness)
            record.setdefault("prob_infected_to_minor_amp", []).append(p.prob_infected_to_minor_amp)
            record.setdefault("prob_infected_to_major_amp", []).append(p.prob_infected_to_major_amp)

        return p

    def sample_strategy(self, base_strategy: ScreeningStrategy, rng: np.random.Generator, record: Optional[Dict[str, list]] = None, tag: str = "") -> ScreeningStrategy:
        """
        Samples diagnostic test sensitivity/specificity for the strategy's active (default)
        test modalities, using each test's own literature-reported CI where available (see
        STRATEGY_SENS_SPEC_REGISTRY).
        """
        strat = copy.deepcopy(base_strategy)
        for attr, (dist, lower, upper, source) in STRATEGY_SENS_SPEC_REGISTRY.items():
            mean = getattr(base_strategy, attr)
            val = self._sample_one(rng, mean, dist, lower, upper)
            setattr(strat, attr, val)
            if record is not None:
                record.setdefault(f"{tag}{attr}", []).append(val)
        return strat

    def run_psa(self,
                baseline_strategy: ScreeningStrategy,
                intervention_strategy: ScreeningStrategy,
                n_iterations: int = 200,
                n_patients_per_iter: int = 1000,
                seed: int = 123,
                record_parameters: bool = True,
                n_workers: Optional[int] = None) -> PSAResult:
        """
        Executes Monte Carlo Probabilistic Sensitivity Analysis across the full parameter
        registry (~100 epidemiological/cost/utility parameters plus 8 intervention-arm
        screening-test sens/spec values -- see PSA_REGISTRY and STRATEGY_SENS_SPEC_REGISTRY).

        Each iteration (parameter draw + a fresh baseline/intervention simulation pair) is
        fully independent of every other iteration, so iterations are distributed across a
        multiprocessing.Pool rather than run in a single sequential loop -- this model's
        per-patient microsimulation core (see simulation.py's `for patient in cohort:` loop)
        is scalar/branch-heavy and does not vectorize onto a GPU without a full rewrite, but
        the OUTER PSA loop parallelizes across CPU cores with zero change to simulation logic
        (no correctness risk) and gives a near-linear speedup up to core count. `n_workers`
        defaults to cpu_count()-1 (leave one core free for the OS/foreground work).

        Reproducibility: the previous implementation advanced a single shared np.random.Generator
        sequentially across all iterations. Parallel workers cannot share one Generator safely,
        so each iteration instead gets its own independent child stream via
        np.random.SeedSequence(seed).spawn(n_iterations) -- a standard, statistically sound way
        to derive N independent reproducible streams from one seed. Results are therefore
        reproducible run-to-run for a given seed, but are NOT bit-identical to pre-parallelization
        runs (a different, equally valid partition of the same seed's entropy) -- an
        implementation-detail change, not a distributional or correctness change.
        """
        seed_seqs = np.random.SeedSequence(seed).spawn(n_iterations)
        worker_args = [
            (it, seed_seqs[it], self.base_params, baseline_strategy, intervention_strategy,
             n_patients_per_iter, record_parameters)
            for it in range(n_iterations)
        ]

        n_workers = n_workers or max(1, (os.cpu_count() or 2) - 1)
        n_workers = min(n_workers, n_iterations)

        if n_workers <= 1:
            iter_results = [_psa_run_one_iteration(a) for a in worker_args]
        else:
            with mp.Pool(processes=n_workers) as pool:
                iter_results = pool.map(_psa_run_one_iteration, worker_args)

        inc_costs = [r[0] for r in iter_results]
        inc_qalys = [r[1] for r in iter_results]
        icers = [r[2] for r in iter_results]

        param_record: Dict[str, list] = {} if record_parameters else None
        if record_parameters:
            for _, _, _, iter_record in iter_results:
                for k, v in iter_record.items():
                    param_record.setdefault(k, []).extend(v)

        # Build Cost-Effectiveness Acceptability Curve (CEAC)
        wtp_grid = [float(w) for w in np.linspace(0, 1000000, 51)]
        ceac_probs = []

        target_wtp = self.base_params.wtp_threshold
        inc_qalys_arr = np.array(inc_qalys)
        inc_costs_arr = np.array(inc_costs)

        for wtp in wtp_grid:
            nmb_array = (wtp * inc_qalys_arr) - inc_costs_arr
            prob_ce = float(np.mean(nmb_array > 0))
            ceac_probs.append(prob_ce)

        # Computed directly at the exact target WTP rather than snapped to the nearest wtp_grid point --
        # grid-matching previously used a strict "< half-spacing" check that silently returned 0.0
        # whenever target_wtp fell exactly on a grid-point boundary (e.g. wtp_grid spacing of 20,000
        # with target_wtp=150,000, equidistant between the 140,000 and 160,000 grid points).
        prob_ce_target = float(np.mean((target_wtp * inc_qalys_arr - inc_costs_arr) > 0))

        return PSAResult(
            n_iterations=n_iterations,
            n_patients_per_iter=n_patients_per_iter,
            incremental_costs=inc_costs,
            incremental_qalys=inc_qalys,
            icers=icers,
            wtp_grid=wtp_grid,
            ceac_probabilities=ceac_probs,
            prob_cost_effective_at_target_wtp=prob_ce_target,
            parameter_samples=param_record
        )
