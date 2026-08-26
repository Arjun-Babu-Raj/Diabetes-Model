import os
import csv
import math
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, Any, Optional

@dataclass
class ModelParameters:
    # General simulation parameters
    discount_rate: float = 0.03
    start_age: int = 30
    time_horizon: int = 30
    # INR per QALY. Chugh Y, Jyani G, Kar SS, Patro BK, Trivedi M, Albert S, Raman S, Rajsekar K,
    # Prinja S. Estimating the Willingness-to-Pay per Quality-Adjusted Life-Year to Aid Health
    # Technology Assessment in India. Value Health. 2025 Oct 30. doi:10.1016/j.jval.2025.10.007 --
    # first empirical WTP/QALY estimate for India (n=5,460, 6 states); mean weighted WTP/QALY
    # Rs.212,307 (range Rs.170,414-258,985 across health states, ~1.0-1.52x GDP per capita).
    # Supersedes the earlier Rs.150,000/200,000 (~1x GDP per capita) convention, which was never
    # itself a literature-derived India-specific estimate.
    wtp_threshold: float = 212307.0
    
    # Prevalence & Coverage
    prev_diabetes: float = 0.034
    prev_prediabetes: float = 0.058
    prev_hypertension: float = 0.010
    coverage_routine_diag: float = 0.003
    coverage_treatment_dm: float = 0.54
    coverage_treatment_htn: float = 0.20
    coverage_treatment_both: float = 0.54

    # Mortality rates by age bracket
    age_mortality: Dict[str, float] = field(default_factory=lambda: {
        "25-30": 0.002, "30-35": 0.002, "35-40": 0.002, "40-45": 0.003,
        "45-50": 0.005, "50-55": 0.008, "55-60": 0.013, "60-65": 0.019,
        "65-70": 0.030, "70-75": 0.046, "75-80": 0.068, "80-85": 0.110
    })

    # Asymptotic ceiling on cumulative hypertension prevalence at any age (see
    # get_baseline_hypertension_prevalence() docstring for the literature basis). Prevents the age-band
    # incidence table below from compounding toward ~100% prevalence at older ages.
    hypertension_prevalence_ceiling: float = 0.50

    # Per-instance memoization for get_baseline_hypertension_prevalence() -- that method compounds
    # an O(age-30) loop on every call and is invoked ~once per non-hypertensive patient per cycle,
    # so caching by age turns repeated identical compoundings (same age recurs across many patients
    # in the same cycle) into O(1) lookups. default_factory keeps the dict per-instance rather than
    # shared across ModelParameters objects (each PSA iteration's copy.deepcopy() gets its own empty
    # cache, so resampled hypertension_incidence/prev_hypertension values are never read through a
    # stale cache from a different parameter set).
    _htn_prevalence_cache: Dict[float, float] = field(default_factory=dict, repr=False, compare=False)

    # Annual probability of developing hypertension, by age bracket (lancet parameters.csv rows 33-38)
    hypertension_incidence: Dict[str, float] = field(default_factory=lambda: {
        "30-34": 0.045, "35-44": 0.065, "45-54": 0.110, "55-64": 0.162, "65+": 0.153
    })

    # Diabetes-duration hazard multiplier: exp(rr_per_year * diabetes_duration_years), applied to the
    # relevant complication risk equations. Defaults to 0.0 (no effect) here -- the main CEA pipeline,
    # PSA, and Option A internal calibration all run with this OFF, preserving their original fit against
    # lancet parameters.csv's own 30-year targets (R2=0.98, MAPE=9.7%).
    #
    # A CURES-159/CURES-150-fitted value (0.10 for all three categories, with *_risk_scale left at 1.0)
    # IS used, but only inside run_cures_external_validation.py as an explicit override on that script's
    # own params objects -- not as a default here. This split exists
    # because the two calibration targets turned out to be mutually incompatible under any single
    # duration-hazard model: CURES-159's 9-year retinopathy target (31.6%) is numerically HIGHER than
    # Option A's 30-year target (28.5%) despite the shorter horizon and lower cumulative duration
    # exposure, which is impossible for a monotonically non-decreasing cumulative-incidence process to
    # satisfy simultaneously with the same population/parameterization. Exhaustive joint grid-search
    # fitting (varying both the duration RR and a base-rate scale factor together, see
    # fit_joint_calibration_v2.py) could not reconcile both targets -- Option A's MAPE stayed catastrophic
    # (300%+) under every combination that kept CURES reasonably well fit. This points to a genuine
    # population/definitional mismatch between the two target sources (e.g. lancet parameters.csv's
    # baseline specification may represent an idealized/PHC-screened population, distinct from CURES-159's
    # general community-surveyed cohort) rather than a fixable parameterization gap -- see the debugging
    # session report for the full investigation. NOT sourced from a published duration-hazard coefficient
    # either way (neither lancet parameters.csv nor the project's IHE-DM reference docs supply one).
    microvascular_duration_rr_per_year: float = 0.0
    stroke_duration_rr_per_year: float = 0.0
    chd_duration_rr_per_year: float = 0.0

    # Per-category base-rate scale factors (see docstring above). Left at 1.0 (no-op) as the default;
    # not used by the CURES validation override either, since decoupling duration from the main
    # pipeline removed the need to also compress the base rate to protect Option A's fit.
    retino_risk_scale: float = 1.0
    nephro_risk_scale: float = 1.0
    foot_ulcer_risk_scale: float = 1.0
    stroke_risk_scale: float = 1.0
    chd_risk_scale: float = 1.0

    # Annual transition probabilities
    prediabetes_progression: float = 0.056
    prediabetes_regression: float = 0.00033
    
    # Complication risks (Undiagnosed vs Diagnosed/Treated)
    # Retinopathy
    risk_retino_treated_dm: float = 0.010
    risk_retino_undiag_dm: float = 0.030
    risk_retino_treated_both: float = 0.017
    risk_retino_undiag_both: float = 0.050
    prob_npdr_to_pdr: float = 0.059
    prob_npdr_to_me: float = 0.060
    prob_pdr_to_me: float = 0.060
    # prob_pdr_to_blindness and prob_me_to_blindness are the CSV-sourced values (0.020, 0.030) scaled by
    # 0.15. Over a lifetime horizon, these two late-stage transitions compound unboundedly (no ceiling,
    # same class of issue as the hypertension-prevalence overshoot): at the raw CSV values, 32.7% of all
    # patients who ever develop retinopathy eventually went blind in this model (a 70-year lifetime run),
    # far above real-world clinical expectations. Overall retinopathy onset (prob_npdr_to_pdr/_to_me,
    # unchanged above) already tracks reasonably against real targets, so only the late-stage
    # PDR/ME->blindness transitions were scaled -- fit directly against the one real, unambiguous, lifetime
    # blindness target available (Kaur/Chauhan/Prinja 2021, Table S3, "No screening": 3.6%), which has no
    # competing shorter-horizon target to conflict with (see debugging session report).
    prob_pdr_to_blindness: float = 0.020 * 0.15
    prob_me_to_blindness: float = 0.030 * 0.15

    # Stroke
    risk_stroke_treated_dm: float = 0.0022
    risk_stroke_undiag_dm: float = 0.0027
    risk_stroke_treated_htn: float = 0.0014
    risk_stroke_undiag_htn: float = 0.0030
    risk_stroke_treated_both: float = 0.0071
    risk_stroke_undiag_both: float = 0.0088
    mortality_stroke_acute: float = 0.125

    # Nephropathy
    risk_nephro_treated_dm: float = 0.007
    risk_nephro_undiag_dm: float = 0.022
    risk_nephro_treated_htn: float = 0.004
    risk_nephro_undiag_htn: float = 0.011
    risk_nephro_treated_both: float = 0.0122
    risk_nephro_undiag_both: float = 0.035
    prob_micro_to_macro: float = 0.027
    prob_micro_to_esrd: float = 0.002
    prob_macro_to_esrd: float = 0.022
    prob_esrd_dialysis_to_transplant: float = 0.006
    mortality_esrd: float = 0.163

    # Foot Ulcer / Neuropathy
    risk_ulcer_treated_dm: float = 0.006
    risk_ulcer_undiag_dm: float = 0.026
    risk_ulcer_treated_both: float = 0.013
    risk_ulcer_undiag_both: float = 0.054
    prob_simple_to_infected_ulcer: float = 0.090
    # prob_infected_to_minor_amp / prob_infected_to_major_amp: CSV-sourced values (0.161, 0.049) scaled by
    # 0.125, same structural reasoning and fix technique as prob_pdr_to_blindness/prob_me_to_blindness
    # above (a late-stage terminal transition compounding unboundedly over the 70-year lifetime horizon,
    # overall foot ulcer onset left unchanged and already tracks reasonably). Fit against the one real,
    # unambiguous, lifetime amputation target available (Kaur/Chauhan/Prinja 2021, Table S3, "No
    # screening": 7.58%), which has no competing shorter-horizon target to conflict with.
    prob_infected_to_minor_amp: float = 0.161 * 0.125
    prob_infected_to_major_amp: float = 0.049 * 0.125

    # CHD / MI
    risk_chd_treated_dm: float = 0.008
    risk_chd_undiag_dm: float = 0.011
    risk_chd_treated_htn: float = 0.010
    risk_chd_undiag_htn: float = 0.016
    risk_chd_treated_both: float = 0.014
    risk_chd_undiag_both: float = 0.019
    prob_post_mi_reinfarction: float = 0.001
    mortality_mi_acute: float = 0.089
    mortality_heart_failure: float = 0.112

    # ===================================================================
    # Screening Performance & Cost, BY TEST MODALITY
    # ===================================================================
    # Each complication can be screened with more than one real-world test, each with its
    # own accuracy and cost. Previously this model used a single, uncited sens/spec pair per
    # complication (retinopathy 0.85/0.90, nephropathy 0.85/0.92, foot 0.80/0.88 -- confirmed
    # via repo-wide search to have NO source comment or CSV row anywhere) plus one borrowed,
    # mismatched pair for ASCVD (0.867/0.987 was actually "sensitivity/specificity for blood
    # pressure measurement (anaeroid)" from the Kaur/Chauhan/Prinja 2021 Lancet Public Health
    # source-parameter file, i.e. a hypertension-screening-device statistic, not any ASCVD
    # risk-score's own performance). All values below were sourced via a dedicated literature
    # review; see the debugging/methodology report for the full search process. Every field
    # is a real, cited number, or an explicitly labelled placeholder/proxy where a genuine gap
    # in the literature was found (never a fabricated exact value).

    # --- Retinopathy ---
    # Face-to-face (direct ophthalmoscopy/slit-lamp): sens/spec from Harding SP, Broadbent DM,
    # Neoh C, White MC, Vora J. Sensitivity and specificity of photography and direct
    # ophthalmoscopy in screening for sight threatening eye disease: the Liverpool Diabetic Eye
    # Study. BMJ. 1995;311(7013):1131-1135. UK data -- no India-specific face-to-face-vs-photo
    # comparison was found in the literature search (flagged gap). Cost from Purohit N, Gupta PC,
    # Buttan S, et al. Optimizing Diabetic Retinopathy Screening at Primary Health Centres in
    # India: A Cost-Effectiveness Analysis. PharmacoEconomics Open. 2025;9(4):627-638.
    sens_retino_face_to_face: float = 0.65
    spec_retino_face_to_face: float = 0.97
    cost_test_retino_face_to_face: float = 263.94
    # Tele-screening (non-mydriatic fundus photography, remote grading): sens/spec from
    # Rajalakshmi R, Arulmalar S, Usha M, et al. Validation of Smartphone Based Retinal
    # Photography for Diabetic Retinopathy Screening. PLoS One. 2015;10(9):e0138285 (India,
    # any-DR, vs. 7-field mydriatic photography). Cost from Purohit et al. 2025 ($3.82 * ~83
    # INR/USD, same conversion basis as face-to-face).
    sens_retino_tele: float = 0.927
    spec_retino_tele: float = 0.984
    cost_test_retino_tele: float = 317.06
    # AI-supported screening: real-world Indian PHC deployment figures (deliberately NOT the
    # higher hospital-validated EyeArt numbers -- this model targets PHC-level deployment).
    # Duggal M, Chauhan A, Gupta V, et al. Real-World Evaluation of AI-Driven Diabetic
    # Retinopathy Screening in Public Health Settings: Validation and Implementation Study.
    # JMIR Med Inform. 2025;13:e67529 (Punjab/Chandigarh community health centres, best of 3
    # systems tested). Cost from Purohit et al. 2025 ($4.68 * ~83).
    sens_retino_ai: float = 0.68
    spec_retino_ai: float = 0.96
    cost_test_retino_ai: float = 388.44

    # --- Nephropathy ---
    # ACR (urine Albumin-Creatinine Ratio): sens/spec triangulated from TWO independent studies,
    # not one. Kondapi K, Kumar NL, Moorthy S, Silambanan S. A Study of Association of Urinary
    # Nephrin with Albuminuria in Patients with Diabetic Nephropathy. Indian J Nephrol.
    # 2021;31(2):142-148 (India, n=170) report sens 97.5%/spec 100% for ACR (their
    # "microalbuminuria" row) at a 31 mg/g cutoff -- but their reference categories were
    # THEMSELVES defined by albuminuria staging, making this a near-circular comparison (ACR
    # judged against a grouping largely built from ACR/albuminuria level), which is almost
    # certainly why it comes out at a ceiling. Hasanato RM. Diagnostic efficacy of random albumin
    # creatinine ratio for detection of micro and macro-albuminuria in type 2 diabetes mellitus.
    # Saudi Med J. 2016;37(3):268-273 (Saudi Arabia, n=122) validates ACR against a genuinely
    # independent reference standard (24-hour urinary albumin excretion) and finds sens 100% but
    # spec only 91.3% (microalbuminuria) / 94.1% (macroalbuminuria) -- a real, non-circular
    # specificity estimate well below the ceiling. Cost from Kumar SM, Essakky S, Rajasulochana
    # SR, et al. Cost-effectiveness of population-based screening for microalbuminuria in people
    # with type 2 diabetes mellitus in India. Int J Technol Assess Health Care. 2023;39(1):e66.
    # Point estimates set from this two-study range rather than either single figure: sensitivity
    # 0.975 (Kondapi's own value, comfortably below Hasanato's 100% ceiling); specificity 0.95,
    # deliberately NOT at either study's own point estimate but between Hasanato's more
    # externally-valid 91.3-94.1% and Kondapi's likely-inflated 100%, and consistent with this
    # model's other three specificities (spec_retinopathy 0.97, spec_foot_ulcer 0.88, spec_ascvd
    # 0.903) all sitting below 1.0 rather than nephropathy alone being assumed perfectly specific.
    # A Beta distribution centred exactly on a 0/1 boundary is degenerate regardless of how the
    # point estimate is justified -- see diabetes_engine/psa.py's beta_shape_from_ci notes.
    sens_nephro_acr: float = 0.975
    spec_nephro_acr: float = 0.95
    cost_test_nephro_acr: float = 534.0
    # Serum creatinine / eGFR: sens/spec from Qiu X, Liu C, Ye Y, et al. The diagnostic value of
    # serum creatinine and cystatin C in evaluating glomerular filtration rate in patients with
    # chronic kidney disease: a systematic review and meta-analysis. Oncotarget.
    # 2017;8(42):72985-72999 (pooled, GFR<60 mL/min/1.73m^2 subset; not diabetes/India-specific
    # -- flagged gap). Cost from Kumar et al. 2023 (above).
    sens_nephro_creatinine: float = 0.75
    spec_nephro_creatinine: float = 0.88
    cost_test_nephro_creatinine: float = 162.0
    # Urine dipstick: sens/spec from Nagrebetsky A, Jin J, Stevens R, et al. Diagnostic accuracy
    # of urine dipstick testing in screening for microalbuminuria in type 2 diabetes: a cohort
    # study in primary care. Fam Pract. 2013;30(2):142-152 (UK) -- this is the SAME figure Kumar
    # et al. 2023 (above) uses as their own model input, so it is population/paper-consistent
    # with the cost figure below even though the underlying accuracy study is not Indian. Cost
    # is INFERRED (not directly reported): Kumar et al. 2023's bundled "dipstick -> ACR -> serum
    # creatinine" pathway cost (Rs.1191) minus ACR (Rs.534) minus serum creatinine (Rs.162) =
    # Rs.495; flagged as a derived, not directly observed, figure.
    sens_nephro_dipstick: float = 0.917
    spec_nephro_dipstick: float = 0.440
    cost_test_nephro_dipstick: float = 495.0

    # --- Foot Ulcer / Peripheral Neuropathy ---
    # 10g Semmes-Weinstein Monofilament (SWM): sens/spec from Wang F, Zhang J, Yu J, et al.
    # Diagnostic Accuracy of Monofilament Tests for Detecting Diabetic Peripheral Neuropathy: A
    # Systematic Review and Meta-Analysis. J Diabetes Res. 2017;2017:8787261 (pooled, vs. nerve
    # conduction studies). An India-specific study (Selvaraj K, Deshmukh P, Phatak M, et al.
    # Cureus. 2025;17(9):e91706, n=39) found much lower sensitivity (35.5%, 95% CI 23.7-48.7%)
    # with very wide CIs given the small sample; the pooled meta-analytic estimate is used as the
    # more stable default. NO India-specific unit cost was found for this test in the
    # health-economics literature (only vendor/retail device pricing, not a formal per-test
    # costed estimate) -- cost remains an UNSOURCED PLACEHOLDER, unchanged from the model's
    # original value.
    sens_foot_monofilament: float = 0.53
    spec_foot_monofilament: float = 0.88
    cost_test_foot_monofilament: float = 100.0  # UNSOURCED PLACEHOLDER -- no India cost data found
    # Vibration Perception Threshold (VPT / biothesiometer, 10V cutoff): sens/spec from Selvaraj
    # K, Deshmukh P, Phatak M, et al. Diagnostic Accuracy of Screening Tests for Diabetic
    # Peripheral Neuropathy Among Outpatient Attendees of Follow-Up Care for Diabetes in Central
    # India. Cureus. 2025;17(9):e91706 (India, vs. nerve conduction studies). Cost: same
    # UNSOURCED PLACEHOLDER as monofilament -- no India-specific or differential cost data found
    # for VPT/biothesiometer testing either.
    sens_foot_vpt: float = 0.71
    spec_foot_vpt: float = 0.75
    cost_test_foot_vpt: float = 100.0  # UNSOURCED PLACEHOLDER -- no India cost data found

    # --- ASCVD Risk Screening ---
    # IMPORTANT: this model's ORIGINAL sens_ascvd/spec_ascvd (0.867/0.987) was traced this
    # session to a mismatched source: it is "sensitivity/specificity for blood pressure
    # measurement (anaeroid)" in the Kaur/Chauhan/Prinja 2021 source-parameter file -- a
    # hypertension-screening-DEVICE statistic, not any cardiovascular risk SCORE's performance.
    # The four options below are real risk-assessment tools; see report Section 2/9 for the
    # extensive caveats on evidentiary quality (this is the weakest-evidence arm of the model).
    #
    # Framingham (FRS, fasting-lipid-profile variant) and AHA ASCVD Risk Estimator Plus (the
    # 2013 ACC/AHA Pooled Cohort Equations): sensitivity from Durairaj G, Oommen AT,
    # Gopalakrishna Pillai M. A cross-sectional validation study comparing the accuracy of
    # different risk scores in assessing the risk of acute coronary syndrome among patients in a
    # tertiary care hospital in Kerala. Indian Heart J. 2020 (India, n=1000, >=20% 10-yr risk
    # threshold). SPECIFICITY WAS NOT REPORTED for either score in this or any other study found
    # after an extensive, repeated search (confirmed via direct paper fetch, not just an agent
    # summary) -- the value below is an UNSOURCED PLACEHOLDER, not an empirical estimate; flagged
    # as the single lowest-confidence parameter in this entire model. Both scores also require a
    # lipid panel beyond BP alone; cost uses the India lab-based CVD-screening figure below
    # (Framingham/PCE cannot realistically be delivered at the old BP-only cost).
    sens_ascvd_framingham: float = 0.851
    spec_ascvd_framingham: float = 0.90  # UNSOURCED PLACEHOLDER -- no paired specificity found in the literature
    cost_test_ascvd_framingham: float = 578.0
    sens_ascvd_aha_pce: float = 0.878
    spec_ascvd_aha_pce: float = 0.90  # UNSOURCED PLACEHOLDER -- no paired specificity found in the literature
    cost_test_ascvd_aha_pce: float = 578.0
    # WHO/ISH South-East Asia Region D (SEAR-D) risk prediction charts: the field's actual
    # India/South-Asia-endorsed tool (NPCDCS programme; Lipid Association of India 2023
    # consensus statement explicitly advises AGAINST using the Pooled Cohort Equations in
    # Indians). Split into non-lab (BMI-based) and lab-based (total-cholesterol-based) variants,
    # mirroring the nephropathy dipstick/ACR cost-tier pattern, per Sivanantham P, Kumar S M,
    # Essakky S, et al. Cost-effectiveness of implementing risk-based cardiovascular disease
    # (CVD) management using updated WHO CVD risk prediction charts in India. PLoS One.
    # 2023;18(8):e0285542 (non-lab $0.2 / lab $7 per person, ~Rs.82.5/USD FY2022-23). No study
    # validates SEAR-D against REAL cardiovascular events in an India cohort; the sens/spec below
    # is non-lab-vs-lab-chart CONCORDANCE (a proxy, not true diagnostic accuracy), from Das PA,
    # Dubey M, Kaur R, et al. WHO Non-Lab-Based CVD Risk Assessment: A Reliable Measure in a
    # North Indian Population. Glob Heart. 2022;17(1):64 (n=1018, 5% risk cutoff). The same
    # accuracy figure is used for both cost tiers since no independent lab-chart accuracy data
    # exists to differentiate them.
    sens_ascvd_who_ish_nonlab: float = 0.865
    spec_ascvd_who_ish_nonlab: float = 0.903
    cost_test_ascvd_who_ish_nonlab: float = 16.50
    sens_ascvd_who_ish_lab: float = 0.865
    spec_ascvd_who_ish_lab: float = 0.903
    cost_test_ascvd_who_ish_lab: float = 578.0

    # --- Legacy flat fields (default modality per complication; used wherever a single
    # sens/spec/cost is expected, e.g. ScreeningStrategy's own class-level defaults). Defaults:
    # retinopathy=face-to-face, nephropathy=ACR, foot=monofilament (all unchanged from the
    # model's original single-modality design); ASCVD=WHO/ISH non-lab (replacing the old
    # mismatched BP-cuff statistic with the closest-cost, India-endorsed real option). ---
    sens_retinopathy: float = 0.65
    spec_retinopathy: float = 0.97
    sens_nephropathy: float = 0.975
    spec_nephropathy: float = 0.95
    sens_foot_ulcer: float = 0.53
    spec_foot_ulcer: float = 0.88
    sens_ascvd: float = 0.865
    spec_ascvd: float = 0.903

    TEST_MODALITIES = {
        "retinopathy": ["face_to_face", "tele", "ai"],
        "nephropathy": ["acr", "creatinine", "dipstick"],
        "foot": ["monofilament", "vpt"],
        "ascvd": ["framingham", "aha_pce", "who_ish_nonlab", "who_ish_lab"]
    }
    DEFAULT_MODALITY = {"retinopathy": "face_to_face", "nephropathy": "acr", "foot": "monofilament", "ascvd": "who_ish_nonlab"}

    # Care Seeking Patterns
    prop_public_care: float = 0.254
    prop_private_care: float = 0.746

    # Screening Diagnostic Test Unit Costs (INR ₹)
    # Retinopathy: "Face-to-face screening cost per person" = $3.18 (Gamma, $1.59-$4.77), costed via
    # NHSCD + NSS 75th Round (per-unit-cost-retinopathy-and-nephropathy.txt, supplied by user, sourced
    # from the PharmacoEconomics Open PHC retinopathy-screening CEA). Reported in USD in the source
    # table; converted at an assumed ~INR 83/USD (2023 average) since the paper's own stated exchange
    # rate was not available from this excerpt -- verify against the source paper's Methods if precision
    # matters. $3.18 * 83 = INR 263.94.
    cost_test_retinopathy: float = 263.94  # Digital Retinal Imaging / Fundus Examination (face-to-face)
    # Nephropathy: "Unit cost of ACR" = INR 534 (Gamma, 431-578), from the India population-based
    # microalbuminuria screening CEA (per-unit-cost-retinopathy-and-nephropathy.txt, supplied by user).
    # Matches this model's single-stage screening design (one sens/spec pair) -- NOT the paper's
    # bundled "case identification followed by screening" pathway cost (INR 1,191), which represents a
    # different multi-stage sequential protocol (dipstick -> ACR -> serum creatinine) with its own
    # diagnostic performance, not what this decision tree implements.
    cost_test_nephropathy: float = 534.0   # Urine Microalbuminuria / UACR Test
    cost_test_foot_ulcer: float = 100.0    # 10g Monofilament / Neuropathy Examination -- UNSOURCED PLACEHOLDER, no India-specific unit cost found (see debugging session report)
    cost_test_ascvd: float = 81.09         # BP Measurement & ASCVD Risk Assessment
    cost_hba1c: float = 130.0

    
    # ===================================================================
    # CPI Inflation Adjustment (2018-19 -> ~June 2026 INR terms)
    # ===================================================================
    # The Lancet/Kaur-Chauhan-Prinja source-parameter cost figures below were collected in
    # Oct 2018-Feb 2019 terms. A parallel primary-data reconciliation exercise (data/
    # Master_Parameters_HSUV_and_Cost.csv) explicitly inflation-adjusted the Lancet cost
    # figures it directly compared against primary-survey data, using the following MOSPI
    # CPI (Consumer Price Index, General/All-Items, Combined) methodology:
    #   1. Base period: average of 5 monthly CPI index values (Base 2012=100) for
    #      Oct 2018-Feb 2019 (140.7, 140.8, 140.1, 139.6, 139.9) = 140.22. Source: MOSPI CPI
    #      Press Release for December 2024, Annexure V (dated 13-Jan-2025).
    #   2. Bridged across MOSPI's Feb-2026 base-year revision (2012=100 -> 2024=100) using
    #      MOSPI's own official linking factor for the Combined General index = 0.5267 (valid
    #      only at general/all-items level, not per-group, due to the COICOP-2018
    #      classification change -- so no Health-specific bridge was used).
    #      140.22 x 0.5267 = 73.85. Source: MOSPI "First Press Release of CPI on Base
    #      2024=100" (dated 12-Feb-2026), Technical Note on Base Updation.
    #   3. Target: June 2026 CPI (2024=100, Combined) = Jun-2025 index (102.51) x (1 + 4.38%
    #      YoY) = 107.00. Sources: MOSPI Feb-2026 release; MOSPI CPI Press Release for June
    #      2026 (dated 13-Jul-2026, YoY Combined inflation = 4.38%).
    #   4. CPI_INFLATION_FACTOR = 107.00 / 73.85 = 1.4488 (+44.9% cumulative).
    # This SAME factor is applied here to every OTHER Lancet-sourced cost parameter in this
    # dataclass that was NOT itself one of the rows directly reconciled against primary
    # survey data in Master_Parameters_HSUV_and_Cost.csv (those rows' Final_Value already has
    # this adjustment baked in before any primary-data concordance comparison -- see
    # get_hsuv_cost_reconciliation() / the CSV loader below) -- so that no Lancet-year cost
    # figure is left silently un-adjusted while sitting alongside inflation-adjusted ones.
    CPI_INFLATION_FACTOR: float = 1.4488

    # ===================================================================
    # Annual Treatment & Complication Costs -- Bayesian blend where covered, CPI-inflated
    # Lancet elsewhere
    # ===================================================================
    # Three passes have revised this section: first REPLACING seven fields with the primary
    # survey's raw total-monthly-OOPE figures (reverted -- too broad a cost concept, risked
    # double-counting), then reverting all costs to pure CPI-inflated Lancet, then revising to a
    # Bayesian model (Section 7/11/20) blending a Brar et al. (2023)-centered prior with a
    # frequentist regression fit on ALL primary-survey patients with that complication (not just
    # an isolated single-complication subgroup). That Bayesian pass still used total OOPE
    # (medicine + procedure spend) as the regression outcome, which re-introduced the same
    # double-counting concern the first revert was meant to fix: e.g. retinopathy patients'
    # laser/anti-VEGF procedure spend alone made up 65% of that cluster's total OOPE (39% even in
    # the isolated subgroup), so the "follow-up" coefficient below was picking up cost the
    # simulation then charged AGAIN via cost_laser_treatment. The regression outcome has since
    # been narrowed to medicine-only OOPE (monthly_medicine_expenses_inr_ml), which excludes
    # procedure spend entirely -- procedures remain captured exclusively via the separate one-off
    # Lancet-sourced fields below (cost_laser_treatment, cost_hemodialysis_per_session, etc.),
    # removing the double-count structurally rather than just widening the prior SD around it.
    # (This dropped the retinopathy coefficient from a positive to a NEGATIVE increment -- see
    # cost_retinopathy_followup_annual's own comment below.) Monthly Bayesian_Value x12 gives the
    # annual figure used here (dialysis: x12/156 sessions/yr, matching this model's existing
    # per-session formula). No posterior CI is given in the source CSV -- PSA resampling uses an
    # assumed +/-20% band (see diabetes_engine/psa.py PSA_REGISTRY). All OTHER cost fields (not
    # covered by the Bayesian model) remain CPI-inflated Lancet values only. cost_treat_dm_public
    # is the ONLY baseline-treatment field actually consumed by the simulation loop (see
    # markov_models.py step_patient_one_cycle) -- cost_treat_dm_private/cost_treat_htn_private/
    # cost_treat_both_private are declared but never read anywhere in diabetes_engine.
    cost_treat_dm_public: float = 1718.93 * 12          # = 20,627.16; Bayesian posterior intercept (Section 7/11/20), fit on medicine-only OOPE (not total OOPE, to avoid double-counting procedure costs already charged as one-off items below -- see notes above); frequentist 2052.76, isolated mean 2012.65 (n=27), Lancet prior 2043.89
    cost_treat_dm_private: float = 23916.5 * 1.4488     # = 34,650.23; CPI-inflated only; UNUSED by simulation -- see note above
    cost_treat_htn_public: float = 5078.0 * 1.4488      # = 7,357.01; CPI-inflated Lancet
    cost_treat_htn_private: float = 15035.5 * 1.4488    # = 21,783.43; CPI-inflated only; UNUSED by simulation
    cost_treat_both_public: float = 10559.0 * 1.4488    # = 15,297.88; CPI-inflated Lancet
    cost_treat_both_private: float = 34743.5 * 1.4488   # = 50,336.38; CPI-inflated only; UNUSED by simulation

    # Complication Costs (INR ₹)
    cost_retinopathy_followup_annual: float = 1313.09 * 12  # = 15,757.08; Bayesian posterior (baseline 1718.93 + increment -405.84), fit on N=17 retinopathy patients on medicine-only OOPE; Lancet prior base 2225.84. Increment is now NEGATIVE relative to baseline -- excluding procedure spend (laser/anti-VEGF, which made up 65% of this cluster's total OOPE) removed the double-count against cost_laser_treatment below and revealed retinopathy patients' recurring medicine cost is in fact below the uncomplicated-diabetes baseline.
    cost_laser_treatment: float = 14704.0 * 1.4488      # = 21,303.16; CPI-inflated Lancet (one-off procedure cost)
    cost_mi_medical: float = 28744.0 * 1.4488           # = 41,644.31; CPI-inflated Lancet (acute-event cost)
    cost_ptca: float = 37428.0 * 1.4488                 # = 54,225.69; CPI-inflated Lancet
    cost_cabg: float = 104342.0 * 1.4488                # = 151,170.69; CPI-inflated Lancet
    cost_mi_followup_annual: float = 1685.41 * 12       # = 20,224.92; Bayesian posterior (baseline 1718.93 + increment -33.52), fit on N=24 CVD/MI patients on medicine-only OOPE; Lancet prior base 897.53
    cost_nephropathy_outpatient: float = 3152.87 * 12   # = 37,834.44; Bayesian posterior (baseline 1718.93 + increment 1433.93), fit on N=30 nephropathy patients on medicine-only OOPE; Lancet prior base 915.64
    cost_hemodialysis_per_session: float = 53231.66 * 12 / 156  # = 4,094.74; Bayesian posterior increment (1433.93) x Lancet severity ratio (35.9241), scaled onto baseline; Final monthly total 53,231.66, converted to this model's existing per-session x156-sessions/yr formula
    cost_renal_transplant: float = 85000.0 * 1.4488     # = 123,148.00; CPI-inflated Lancet (one-off procedure)
    cost_stroke_surgical: float = 100000.0 * 1.4488     # = 144,880.00; CPI-inflated Lancet (one-off acute procedure)
    cost_stroke_followup_annual: float = 1083.10 * 12   # = 12,997.20; Bayesian posterior (baseline 1718.93 + increment -635.83), fit on N=4 stroke patients on medicine-only OOPE; Lancet prior base 897.53
    cost_ulcer_medical: float = 1150.0 * 1.4488         # = 1,666.12; CPI-inflated Lancet
    cost_infected_ulcer: float = 1600.67 * 12           # = 19,208.04; Bayesian posterior (baseline 1718.93 + increment -118.26), fit on N=5 foot ulcer patients on medicine-only OOPE; Lancet prior base 775.59
    cost_amputation_surgery: float = 15588.0 * 1.4488   # = 22,583.89; CPI-inflated Lancet (one-off procedure)

    # ===================================================================
    # Utilities (0 to 1) -- Bayesian posterior blend of primary survey + Brar et al. prior
    # ===================================================================
    # Source: data/Master_Parameters_HSUV_and_Cost.csv (Bayesian revision). Every base-state
    # value below is now a Bayesian posterior mean (Section 7/11/20 of the primary-survey
    # analysis) combining (a) a frequentist regression coefficient fit on ALL primary-survey
    # patients with that complication -- not just the isolated single-complication subgroup
    # used in the earlier ±40%-concordance revision -- and (b) a prior centered on the Brar
    # et al. (2023) reference value. This SUPERSEDES the earlier decision rule (keep primary
    # survey if within ±40% of reference, else keep reference outright) -- there is no longer
    # a "pure Lancet fallback" case; every value here is a shrinkage blend. For severity
    # sub-stages not directly isolated in the survey (Macular Edema, Blindness, MI, Heart
    # failure, ESRD dialysis/transplant, Infected/Minor/Major foot outcomes), the value is the
    # cluster's Bayesian base HSUV multiplied by the ORIGINAL Lancet within-cluster severity
    # ratio. HSUV values are dimensionless and require NO CPI inflation adjustment. No
    # posterior credible interval is given in the source CSV -- PSA resampling uses an assumed
    # +/-20% band (see diabetes_engine/psa.py PSA_REGISTRY) pending real posterior SDs.
    utility_healthy: float = 1.000
    utility_uncomplicated_dm: float = 0.7332   # Bayesian posterior intercept; frequentist 0.6886, isolated-subgroup mean 0.7128 (n=27), Lancet prior 0.790
    utility_uncomplicated_htn: float = 0.902   # not covered by the Bayesian model; Lancet unchanged
    utility_dm_htn: float = 0.720              # not covered by the Bayesian model; Lancet unchanged
    utility_npdr: float = 0.7166               # Bayesian posterior (intercept + disutility), fit on N=17 retinopathy patients; frequentist 0.7865, isolated mean 0.8936 (n=7), Lancet prior 0.710
    utility_pdr: float = 0.7166                # same Bayesian posterior as NPDR (CSV does not distinguish NPDR vs PDR)
    utility_macular_edema: float = 0.6661      # severity sub-stage -- Bayesian base HSUV (0.7166) x Lancet severity ratio (0.9296)
    utility_blindness: float = 0.0606          # severity sub-stage -- Bayesian base HSUV (0.7166) x Lancet severity ratio (0.0845)
    utility_stroke: float = 0.5938             # Bayesian posterior, fit on N=4 stroke patients; frequentist 0.5461, isolated mean 0.1515 (n=2), Lancet prior 0.667
    utility_mi: float = 0.7136                 # severity sub-stage -- Bayesian base HSUV (0.7444, Survived MI) x Lancet severity ratio (0.9586)
    utility_survived_mi: float = 0.7444        # Bayesian posterior, fit on N=24 CVD/MI patients; frequentist 0.8088, isolated mean 0.6839 (n=20), Lancet prior 0.700
    utility_heart_failure: float = 0.6466      # severity sub-stage -- Bayesian base HSUV (0.7444) x Lancet severity ratio (0.8686)
    utility_microalbuminuria: float = 0.675    # Bayesian posterior, fit on N=30 nephropathy patients; frequentist 0.7229, isolated mean 0.6837 (n=19), Lancet prior 0.640
    utility_macroalbuminuria: float = 0.675    # same Bayesian posterior as microalbuminuria (CSV does not distinguish)
    utility_esrd_dialysis: float = 0.5379      # severity sub-stage -- Bayesian base HSUV (0.675) x Lancet severity ratio (0.7969)
    utility_esrd_transplant: float = 0.6349    # severity sub-stage -- Bayesian base HSUV (0.675) x Lancet severity ratio (0.9406)
    utility_simple_ulcer: float = 0.3613       # Bayesian posterior, fit on N=5 foot ulcer patients; frequentist 0.0776, isolated mean -0.5604 (n=2, invalid raw value), Lancet prior 0.610 -- still well below prior despite shrinkage, flagged low-confidence
    utility_infected_ulcer: float = 0.3376     # severity sub-stage -- Bayesian base HSUV (0.3613) x Lancet severity ratio (0.9344)
    utility_minor_amp: float = 0.3317          # severity sub-stage -- Bayesian base HSUV (0.3613) x Lancet severity ratio (0.9180)
    utility_major_amp: float = 0.3021          # severity sub-stage -- Bayesian base HSUV (0.3613) x Lancet severity ratio (0.8361)

    # Incidence of T2DM (Annual rate in general population)
    annual_t2dm_incidence_rate: float = 0.00325  # ~0.325% per year (prediabetes prev 5.8% * progression 5.6%)

    def get_background_mortality(self, age: float) -> float:
        if age < 30:
            return self.age_mortality["25-30"]
        elif age < 35:
            return self.age_mortality["30-35"]
        elif age < 40:
            return self.age_mortality["35-40"]
        elif age < 45:
            return self.age_mortality["40-45"]
        elif age < 50:
            return self.age_mortality["45-50"]
        elif age < 55:
            return self.age_mortality["50-55"]
        elif age < 60:
            return self.age_mortality["55-60"]
        elif age < 65:
            return self.age_mortality["60-65"]
        elif age < 70:
            return self.age_mortality["65-70"]
        elif age < 75:
            return self.age_mortality["70-75"]
        elif age < 80:
            return self.age_mortality["75-80"]
        else:
            return self.age_mortality["80-85"]

    def _get_hypertension_incidence_raw(self, age: float) -> float:
        """Raw age-band annual incidence straight from lancet parameters.csv (rows 33-38), with no
        prevalence ceiling applied. Not called directly outside this class -- see
        get_hypertension_incidence() for the ceiling-respecting version actually used by the model."""
        if age < 35:
            return self.hypertension_incidence["30-34"]  # also used as the floor for age < 30 (no CSV data below 30)
        elif age < 45:
            return self.hypertension_incidence["35-44"]
        elif age < 55:
            return self.hypertension_incidence["45-54"]
        elif age < 65:
            return self.hypertension_incidence["55-64"]
        else:
            return self.hypertension_incidence["65+"]

    def resolve_test_performance(self, complication: str, modality: Optional[str] = None):
        """
        Looks up (sensitivity, specificity, unit_cost) for a given complication + test modality,
        e.g. resolve_test_performance("retinopathy", "tele") -> (0.927, 0.984, 317.06). If
        modality is None, uses DEFAULT_MODALITY for that complication. See TEST_MODALITIES for
        the valid modality strings per complication.
        """
        prefix = {"retinopathy": "retino", "nephropathy": "nephro", "foot": "foot", "ascvd": "ascvd"}[complication]
        modality = modality or self.DEFAULT_MODALITY[complication]
        if modality not in self.TEST_MODALITIES[complication]:
            raise ValueError(f"Unknown modality '{modality}' for {complication}; valid: {self.TEST_MODALITIES[complication]}")
        sens = getattr(self, f"sens_{prefix}_{modality}")
        spec = getattr(self, f"spec_{prefix}_{modality}")
        cost = getattr(self, f"cost_test_{prefix}_{modality}")
        return sens, spec, cost

    def get_hypertension_incidence(self, age: float) -> float:
        """
        Annual probability of a currently-non-hypertensive patient developing hypertension this cycle,
        respecting hypertension_prevalence_ceiling. Derived from get_baseline_hypertension_prevalence()
        (the ceiling-capped cumulative curve) via the standard hazard-from-cumulative-incidence identity
        p(age->age+1) = [F(age+1) - F(age)] / [1 - F(age)], rather than returning the raw CSV table value
        directly -- this guarantees the per-cycle Markov transition in markov_models.py asymptotes toward
        the same literature-anchored ceiling as the baseline cohort sampling, instead of drifting toward
        ~100% prevalence at older ages (see debugging session report for the literature check that found
        this project's earlier uncapped implementation reached 92.6% prevalence by age 58, exceeding every
        published ceiling for Indian T2DM populations).
        """
        p_now = self.get_baseline_hypertension_prevalence(age)
        if p_now >= 1.0:
            return 0.0
        p_next = self.get_baseline_hypertension_prevalence(age + 1.0)
        return max(0.0, (p_next - p_now) / (1.0 - p_now))

    def get_duration_multiplier(self, duration_years: float, rr_per_year: float, cap_years: float = 25.0) -> float:
        """Exponential (proportional-hazards-style) risk multiplier for years since T2DM diagnosis.
        Capped at cap_years: the coefficient was fit against CURES cohorts whose simulated duration
        never exceeds ~18 years (baseline duration + follow-up horizon). Extrapolating the same
        constant per-year exponential hazard across a full 30-year simulated lifetime (as the main
        CEA/internal-calibration cohort runs) compounds unboundedly and is not supported by any fitted
        data range -- capping avoids extrapolating past what was actually calibrated."""
        return math.exp(rr_per_year * min(max(0.0, duration_years), cap_years))

    def get_baseline_hypertension_prevalence(self, age: float) -> float:
        """
        Cross-sectional cumulative hypertension prevalence at cohort entry age, derived by compounding
        the raw CSV age-band incidence forward year-by-year from prev_hypertension at age 30 (the CSV's
        "Prevalence of hypertension India at 30 yrs" anchor), then rescaled to asymptote toward
        hypertension_prevalence_ceiling instead of 100%. Used so patients entering the simulation older
        than 30 start with an age-appropriate hypertension prevalence instead of the flat 30-yr rate.

        The rescaling (multiplying the uncapped survival-based curve by the ceiling) is a standard way to
        impose an asymptotic ceiling on an otherwise-unbounded compounding hazard: since the uncapped
        curve already ranges from 0 toward 1 as age increases, multiplying by the ceiling makes it range
        from 0 toward the ceiling instead, while preserving the CSV's real age-band incidence SHAPE.
        hypertension_prevalence_ceiling defaults to 0.50, anchored to the T2DM-specific literature range
        found during this project's literature check: ~43-44% national diabetic-specific prevalence, a
        broader clinical review range of 50-80%, and ~50% by age >=50 in a multicentre newly-diagnosed
        T2DM study -- 0.50 sits at the lower/conservative end of that range rather than the upper end.
        """
        # Cache key: -1 sentinel for the age<=30.0 branch (constant regardless of exact age in that
        # range), else int(round(age)) for the compounding branch -- these must use DISTINCT keys
        # even where they'd round to the same integer (e.g. age=30.0 exactly vs age=30.3, both
        # "round to 30"), because they compute different formulas and are not interchangeable:
        # an earlier version of this cache collapsed both onto key=30 and silently returned the
        # wrong branch's cached value for ages just above 30. Patients enter the cohort at
        # continuous, mostly-distinct fractional ages, so keying on the raw float (instead of the
        # rounded age the result actually depends on) would give a near-unique key per patient and
        # barely cache anything, despite every patient's per-cycle age trajectory landing on the
        # same integer years as everyone else's once rounded.
        key = -1 if age <= 30.0 else int(round(age))
        cached = self._htn_prevalence_cache.get(key)
        if cached is not None:
            return cached
        if age <= 30.0:
            result = min(self.hypertension_prevalence_ceiling, self.prev_hypertension)
            self._htn_prevalence_cache[key] = result
            return result
        survival = 1.0 - self.prev_hypertension
        a = 30
        target = int(round(age))
        while a < target:
            survival *= (1.0 - self._get_hypertension_incidence_raw(float(a)))
            a += 1
        uncapped_prevalence = min(1.0, max(0.0, 1.0 - survival))
        result = self.hypertension_prevalence_ceiling * uncapped_prevalence
        self._htn_prevalence_cache[key] = result
        return result

    def to_dict(self) -> Dict[str, Any]:
        """Serializes parameter fields to a dictionary for API/Excel tab integration."""
        res = {}
        for key, value in self.__dict__.items():
            if isinstance(value, (int, float, str, bool)):
                res[key] = value
        return res

    def update_from_dict(self, updates: Dict[str, Any]):
        """Updates parameter fields from a dictionary of overrides."""
        for key, value in updates.items():
            if hasattr(self, key):
                attr_type = type(getattr(self, key))
                try:
                    setattr(self, key, attr_type(value))
                except (ValueError, TypeError):
                    pass


def load_parameters_from_csv(csv_path: str, overrides: Optional[Dict[str, Any]] = None) -> ModelParameters:
    """Parses parameters from lancet parameters.csv into ModelParameters object and applies custom overrides."""
    params = ModelParameters()
    if os.path.exists(csv_path):
        try:
            with open(csv_path, mode='r', encoding='utf-8') as f:
                reader = csv.reader(f)
                headers = next(reader, None)
                for row in reader:
                    if not row or len(row) < 2:
                        continue
                    category = row[0].strip()
                    val_str = row[1].strip().replace(',', '')
                    try:
                        val = float(val_str)
                    except ValueError:
                        continue

                    if category == "Discount rate":
                        params.discount_rate = val
                    elif category == "Age at start of screening":
                        params.start_age = int(val)
                    elif category == "Prevalence of diabetes India (at 30 years)":
                        params.prev_diabetes = val
                    elif category == "Prevalence of prediabetes India (at 30 years)":
                        params.prev_prediabetes = val
                    elif category == "Prevalence of hypertension India at 30 yrs":
                        params.prev_hypertension = val
                    elif category == "Coverage of treatment for diabetes India":
                        params.coverage_treatment_dm = val
                    elif category == "Coverage of Treatment hypertension":
                        params.coverage_treatment_htn = val
                    elif category == "Annual probability of progression of prediabetes to diabetes":
                        params.prediabetes_progression = val
                    # NOTE: utility_* categories (Uncomplicated diabetes, Uncomplicated
                    # hypertension, NPDR/PDR, Macular Edema, Blindness, Stroke, MI, Heart
                    # failure, ESRD dialysis/transplant, Simple/Infected ulcer, Minor/Major
                    # amputation) are DELIBERATELY NOT auto-loaded from this raw CSV anymore.
                    # They are now sourced from the dataclass defaults above, which hold the
                    # primary-survey-reconciled Final_Value figures (data/Master_Parameters_
                    # HSUV_and_Cost.csv) rather than the raw, un-reconciled Lancet CSV values
                    # this loader would otherwise overwrite them with. See the "Utilities"
                    # section comment block above for the full reconciliation methodology.
        except Exception as e:
            print(f"Warning: Exception reading CSV {csv_path}: {e}")

    if overrides:
        params.update_from_dict(overrides)

    return params

