import numpy as np
from typing import Dict, Any, Tuple, Optional
from .patient import Patient
from .parameters import ModelParameters

class ScreeningStrategy:
    def __init__(self,
                 name: str = "Annual Multi-Complication Screening",
                 screening_interval: int = 1,
                 # Per-complication screening frequency (years), independent of the other three
                 # complications and of the general `screening_interval` above. Each defaults to
                 # `screening_interval` when not given, so every existing caller that only sets
                 # `screening_interval` (the historical single shared frequency) is unaffected.
                 # Added to support re-optimizing a bundled strategy's frequency PER complication
                 # (e.g. ASCVD annually, nephropathy/foot every 10 years, retinopathy not screened)
                 # instead of forcing all four complications onto one shared cadence -- see Section
                 # 8's finding that each complication's own NMB-maximizing frequency differs.
                 screening_interval_retino: Optional[int] = None,
                 screening_interval_nephro: Optional[int] = None,
                 screening_interval_foot: Optional[int] = None,
                 screening_interval_ascvd: Optional[int] = None,
                 screen_retinopathy: bool = True,
                 screen_nephropathy: bool = True,
                 screen_foot: bool = True,
                 screen_ascvd: bool = True,
                 sens_retino: float = 0.65,
                 spec_retino: float = 0.97,
                 sens_nephro: float = 0.975,
                 spec_nephro: float = 0.95,
                 sens_foot: float = 0.53,
                 spec_foot: float = 0.88,
                 sens_ascvd: float = 0.865,
                 spec_ascvd: float = 0.903,
                 retino_test: str = "face_to_face",
                 nephro_test: str = "acr",
                 foot_test: str = "monofilament",
                 ascvd_test: str = "who_ish_nonlab",
                 # Hazard ratios for progression once a patient is detected and under treatment.
                 # Previously 0.40/0.60 (60%/40% risk reduction) -- a materially more optimistic
                 # treatment effect than actual trial evidence supports. Revised to match UKPDS/
                 # ADVANCE reported effect sizes: UKPDS 33/UKPDS 80 microvascular endpoints (kidney
                 # events HR 0.80, 95% CI 0.72-0.88; eye events HR 0.87, 95% CI 0.76-1.00; ~25%
                 # composite microvascular risk reduction) support treatment_hr_micro ~0.75, not
                 # 0.40. UKPDS 80 post-trial legacy MI HR 0.85 (95% CI 0.76-0.94) and the ADVANCE
                 # trial's major vascular event HR 0.91 (95% CI 0.83-1.00) support treatment_hr_macro
                 # ~0.85, not 0.60. See diabetes_engine/psa.py's STRATEGY_SENS_SPEC_REGISTRY for the
                 # corresponding PSA uncertainty bands (both parameters are now resampled).
                 treatment_hr_micro: float = 0.75,  # 25% reduction in progression if treated (UKPDS 33/80)
                 treatment_hr_macro: float = 0.85,  # 15% reduction in ASCVD progression if treated (UKPDS 80/ADVANCE)
                 # Probability that a screening-detected hypertensive patient actually starts
                 # antihypertensive treatment. Kept as a SEPARATE parameter from
                 # ModelParameters.coverage_treatment_htn (which governs the baseline cohort's
                 # and standard-care arm's spontaneous-diagnosis treatment-initiation rate) so the
                 # two pathways can be varied independently. Point estimate 0.80, from Raghuveer P,
                 # et al. "Opportunistic screening for diabetes mellitus and hypertension in
                 # primary care settings in Karnataka, India." F1000Research. 2020;9:335 -- two
                 # PHCs, Dakshina Kannada district: of 55 newly-diagnosed hypertensives detected
                 # via opportunistic PHC screening, 44 (80%) were initiated on antihypertensive
                 # treatment at the same visit. This is the closer structural match to what this
                 # model's screening strategy represents (a formal, clinician-led PHC screening
                 # program) than the alternative estimate located (Das H, et al. J Hum Hypertens.
                 # 2023;37(11):1033-1039, a decentralized Bihar pharmacy task-sharing model with
                 # much more attrition: of 740 newly-detected elevated-BP individuals, only
                 # 86 (12%) reached programme enrollment, and just 34.8% of ALL enrolled patients
                 # completed even one follow-up visit) -- see STRATEGY_SENS_SPEC_REGISTRY in
                 # diabetes_engine/psa.py for how both studies inform this parameter's PSA
                 # uncertainty band. Previously defaulted to 0.20 (arbitrarily copied from
                 # coverage_treatment_htn, with no independent evidence).
                 screening_htn_treatment_rate: float = 0.80):
        self.name = name
        self.screening_interval = screening_interval
        self.screening_interval_retino = screening_interval_retino if screening_interval_retino is not None else screening_interval
        self.screening_interval_nephro = screening_interval_nephro if screening_interval_nephro is not None else screening_interval
        self.screening_interval_foot = screening_interval_foot if screening_interval_foot is not None else screening_interval
        self.screening_interval_ascvd = screening_interval_ascvd if screening_interval_ascvd is not None else screening_interval
        self.screen_retinopathy = screen_retinopathy
        self.screen_nephropathy = screen_nephropathy
        self.screen_foot = screen_foot
        self.screen_ascvd = screen_ascvd

        self.sens_retino = sens_retino
        self.spec_retino = spec_retino
        self.sens_nephro = sens_nephro
        self.spec_nephro = spec_nephro
        self.sens_foot = sens_foot
        self.spec_foot = spec_foot
        self.sens_ascvd = sens_ascvd
        self.spec_ascvd = spec_ascvd

        # Which test modality each sens/spec pair above corresponds to -- metadata only
        # (labeling/reporting), does not affect simulation logic. See ModelParameters.
        # TEST_MODALITIES for the full option set per complication.
        self.retino_test = retino_test
        self.nephro_test = nephro_test
        self.foot_test = foot_test
        self.ascvd_test = ascvd_test

        self.treatment_hr_micro = treatment_hr_micro
        self.treatment_hr_macro = treatment_hr_macro
        self.screening_htn_treatment_rate = screening_htn_treatment_rate


class DecisionTreeEvaluator:
    def __init__(self, params: ModelParameters, strategy: ScreeningStrategy):
        self.params = params
        self.strategy = strategy

    def evaluate_patient_screening(self, patient: Patient, cycle: int, rng: np.random.Generator) -> float:
        """
        Evaluates decision tree screening logic between model cycles.
        Returns total screening & workup cost incurred in this cycle for this patient.
        """
        if not patient.is_alive:
            return 0.0

        screening_cost_incurred = 0.0

        # Each complication is gated by its OWN screening_interval_<comp> (defaults to the
        # strategy's shared `screening_interval` when not overridden -- see ScreeningStrategy
        # docstring comment), rather than one interval shared by all four, so a strategy can
        # screen e.g. ASCVD annually while nephropathy/foot run every 10 years and retinopathy
        # is off entirely. An interval of 0 means that complication is never screened.

        # ---------------------------------------------------------------------
        # 1. RETINOPATHY SCREENING DECISION TREE
        # ---------------------------------------------------------------------
        if (self.strategy.screen_retinopathy and self.strategy.screening_interval_retino > 0
                and cycle % self.strategy.screening_interval_retino == 0
                and not patient.retino_under_treatment):
            if patient.retino_fp_cooldown > 0:
                # Sitting out this screening round following last round's false positive --
                # no test performed, no cost incurred, no re-roll of TP/FP this cycle.
                patient.retino_fp_cooldown -= 1
            else:
                # Incur specific Retinopathy unit screening test cost
                screening_cost_incurred += getattr(self.params, 'cost_test_retinopathy', 263.94)

                # Check true disease presence (NPDR, PDR, or ME)
                has_retino = patient.retinopathy_state in ["NPDR", "PDR", "ME"]

                if has_retino:
                    if rng.random() < self.strategy.sens_retino:
                        # TRUE POSITIVE (TP)
                        patient.retino_screened_tp = True
                        patient.retino_under_treatment = True
                        # Incur laser/intervention treatment cost once upon diagnosis
                        screening_cost_incurred += self.params.cost_laser_treatment
                    else:
                        # FALSE NEGATIVE (FN)
                        patient.retino_screened_tp = False
                else:
                    if rng.random() > self.strategy.spec_retino:
                        # FALSE POSITIVE (FP): incurs 1 cycle's workup cost, then sits out the
                        # next screening round before resuming normal testing.
                        screening_cost_incurred += self.params.cost_retinopathy_followup_annual
                        patient.retino_fp_cooldown = 1

        # ---------------------------------------------------------------------
        # 2. NEPHROPATHY SCREENING DECISION TREE
        # ---------------------------------------------------------------------
        if (self.strategy.screen_nephropathy and self.strategy.screening_interval_nephro > 0
                and cycle % self.strategy.screening_interval_nephro == 0
                and not patient.nephro_under_treatment):
            if patient.nephro_fp_cooldown > 0:
                patient.nephro_fp_cooldown -= 1
            else:
                # Incur specific Nephropathy unit screening test cost
                screening_cost_incurred += getattr(self.params, 'cost_test_nephropathy', 534.0)
                has_nephro = patient.nephropathy_state in ["MICRO", "MACRO"]

                if has_nephro:
                    if rng.random() < self.strategy.sens_nephro:
                        # TP -- no separate initiation cost here: the Markov engine already
                        # charges cost_nephropathy_outpatient unconditionally every cycle the
                        # patient is in MICRO/MACRO state, including this diagnosis cycle, so
                        # adding it again here would double-count it.
                        patient.nephro_screened_tp = True
                        patient.nephro_under_treatment = True
                    else:
                        # FN
                        patient.nephro_screened_tp = False
                else:
                    if rng.random() > self.strategy.spec_nephro:
                        # FP: incurs 1 cycle's workup cost, then sits out the next screening
                        # round before resuming normal testing (same pattern as the other three
                        # complications).
                        screening_cost_incurred += self.params.cost_nephropathy_outpatient
                        patient.nephro_fp_cooldown = 1

        # ---------------------------------------------------------------------
        # 3. FOOT ULCER / NEUROPATHY SCREENING DECISION TREE
        # ---------------------------------------------------------------------
        if (self.strategy.screen_foot and self.strategy.screening_interval_foot > 0
                and cycle % self.strategy.screening_interval_foot == 0
                and not patient.foot_under_treatment):
            if patient.foot_fp_cooldown > 0:
                patient.foot_fp_cooldown -= 1
            else:
                # Incur specific Foot Ulcer unit screening test cost
                screening_cost_incurred += getattr(self.params, 'cost_test_foot_ulcer', 100.0)
                has_foot_prob = patient.foot_state in ["SIMPLE_ULCER", "INFECTED_ULCER"]

                if has_foot_prob:
                    if rng.random() < self.strategy.sens_foot:
                        # TP -- no separate initiation cost here: the Markov engine already
                        # charges cost_ulcer_medical unconditionally every cycle the patient is
                        # in SIMPLE_ULCER state, including this diagnosis cycle, so adding it
                        # again here would double-count it.
                        patient.foot_screened_tp = True
                        patient.foot_under_treatment = True
                    else:
                        # FN
                        patient.foot_screened_tp = False
                else:
                    if rng.random() > self.strategy.spec_foot:
                        # FP
                        screening_cost_incurred += self.params.cost_ulcer_medical
                        patient.foot_fp_cooldown = 1

        # ---------------------------------------------------------------------
        # 4. ASCVD RISK SCREENING DECISION TREE (Stroke & MI)
        # ---------------------------------------------------------------------
        if (self.strategy.screen_ascvd and self.strategy.screening_interval_ascvd > 0
                and cycle % self.strategy.screening_interval_ascvd == 0
                and not patient.ascvd_under_treatment):
            if patient.ascvd_fp_cooldown > 0:
                patient.ascvd_fp_cooldown -= 1
            else:
                # Incur specific ASCVD Risk unit screening test cost
                screening_cost_incurred += getattr(self.params, 'cost_test_ascvd', 81.09)
                has_ascvd_risk = patient.has_hypertension or patient.has_mi or patient.has_stroke

                if has_ascvd_risk:
                    if rng.random() < self.strategy.sens_ascvd:
                        # TP
                        patient.ascvd_screened_tp = True
                        # ascvd_under_treatment means "diagnosed" only -- set unconditionally so
                        # this patient exits the ASCVD screening pool (matching retino/nephro/
                        # foot's _under_treatment convention: once detected, stop re-testing for
                        # this complication), regardless of whether treatment then actually
                        # succeeds. It does NOT by itself grant any risk-reduction benefit.
                        patient.ascvd_under_treatment = True
                        # Whether detection actually translates into STARTED, EFFECTIVE treatment
                        # (medication actually begun and taken) is a separate question, gated by
                        # strategy.screening_htn_treatment_rate -- a SEPARATE parameter from
                        # ModelParameters.coverage_treatment_htn (which the spontaneous-diagnosis
                        # pathway uses in markov_models.py _step_hypertension, for BOTH arms),
                        # kept independent so a screening-specific treatment-initiation scenario
                        # can be tested without also changing the baseline/standard-care arm's
                        # spontaneous-diagnosis rate (which would confound the incremental
                        # comparison). A SINGLE roll determines this for the patient, applied to
                        # BOTH ascvd_treatment_effective (gates treatment_hr_macro's hazard-ratio
                        # risk reduction, markov_models.py -- applies to every TP-detected
                        # ASCVD-risk patient, including MI/stroke-only secondary-prevention cases
                        # with no hypertension) and, for hypertensive patients specifically,
                        # treated_htn (selects the lower-risk risk_stroke_treated_both/
                        # risk_chd_treated_both tier in _step_macrovascular -- a mechanism
                        # entirely separate from the hazard-ratio multiplier). Using one shared
                        # roll for both keeps them consistent: a patient cannot get one benefit
                        # without the other, since both represent the same real-world event (this
                        # patient actually began treatment).
                        #   Previously, ascvd_under_treatment ALONE (unconditional on every TP
                        # detection) gated treatment_hr_macro, so the hazard-ratio benefit was
                        # granted purely for being DETECTED, independent of screening_htn_
                        # treatment_rate entirely -- confirmed via a break-even sensitivity sweep
                        # on the frequency-reoptimized bundle (Section 8) showing NMB stayed
                        # strongly positive (mean +Rs.15,125) even at screening_htn_treatment_
                        # rate=0, which is impossible if the hazard-ratio benefit genuinely
                        # required treatment to have started. This was the same detection-equals-
                        # treatment conflation already found and fixed for treated_htn earlier,
                        # in a second, previously-unfixed location. No separate cost added here:
                        # flipping treated_htn makes the Markov engine's base treatment cost
                        # selector (step_patient_one_cycle) charge cost_treat_htn_public/
                        # cost_treat_both_public starting this same cycle, so charging it again
                        # here would double-count it.
                        patient_starts_treatment = rng.random() < self.strategy.screening_htn_treatment_rate
                        patient.ascvd_treatment_effective = patient_starts_treatment
                        if patient.has_hypertension:
                            patient.treated_htn = patient_starts_treatment
                    else:
                        # FN
                        patient.ascvd_screened_tp = False
                else:
                    if rng.random() > self.strategy.spec_ascvd:
                        # FP
                        screening_cost_incurred += self.params.cost_treat_htn_public
                        patient.ascvd_fp_cooldown = 1

        return screening_cost_incurred

