import numpy as np
from typing import Tuple, List, Callable
from .patient import Patient
from .parameters import ModelParameters
from .screening_decision_tree import ScreeningStrategy

class MarkovEngine:
    def __init__(self, params: ModelParameters, strategy: ScreeningStrategy):
        self.params = params
        self.strategy = strategy

    def _followup_increment(self, bayesian_annual_cost: float) -> float:
        """
        The Bayesian-derived complication follow-up costs (cost_retinopathy_followup_annual,
        cost_nephropathy_outpatient, cost_hemodialysis_per_session, cost_stroke_followup_annual,
        cost_mi_followup_annual, cost_infected_ulcer -- see each field's comment in parameters.py)
        are each (shared baseline treatment cost + complication-specific increment), not a
        standalone add-on: the baseline is already charged once per cycle via the base treatment
        cost selector in step_patient_one_cycle, so only the increment belongs here to avoid
        double-counting it.
        """
        return bayesian_annual_cost - self.params.cost_treat_dm_public

    def _step_retinopathy(self, patient: Patient, rng: np.random.Generator, micro_hr: float) -> float:
        """Evaluates Retinopathy Markov state transitions for 1 cycle."""
        cycle_cost = 0.0
        retino_state = patient.retinopathy_state

        if retino_state == "NORMAL":
            if patient.treated_diabetes and patient.treated_htn:
                p_inc = self.params.risk_retino_treated_both
            elif patient.has_diabetes and patient.has_hypertension:
                p_inc = self.params.risk_retino_undiag_both
            elif patient.treated_diabetes:
                p_inc = self.params.risk_retino_treated_dm
            else:
                p_inc = self.params.risk_retino_undiag_dm
            
            p_inc *= micro_hr
            if rng.random() < p_inc:
                patient.retinopathy_state = "NPDR"
                patient.has_ever_retino = True

        elif retino_state == "NPDR":
            cycle_cost += self._followup_increment(self.params.cost_retinopathy_followup_annual)
            p_pdr = self.params.prob_npdr_to_pdr * micro_hr
            p_me = self.params.prob_npdr_to_me * micro_hr
            
            rand_val = rng.random()
            if rand_val < p_pdr:
                patient.retinopathy_state = "PDR"
                patient.has_ever_retino = True
            elif rand_val < (p_pdr + p_me):
                patient.retinopathy_state = "ME"
                patient.has_ever_retino = True

        elif retino_state == "PDR":
            cycle_cost += self._followup_increment(self.params.cost_retinopathy_followup_annual)
            p_me = self.params.prob_pdr_to_me * micro_hr
            p_blind = self.params.prob_pdr_to_blindness * micro_hr
            
            rand_val = rng.random()
            if rand_val < p_blind:
                patient.retinopathy_state = "BLIND"
                patient.has_ever_retino = True
                patient.has_ever_blindness = True
            elif rand_val < (p_blind + p_me):
                patient.retinopathy_state = "ME"
                patient.has_ever_retino = True

        elif retino_state == "ME":
            cycle_cost += self._followup_increment(self.params.cost_retinopathy_followup_annual)
            p_blind = self.params.prob_me_to_blindness * micro_hr
            if rng.random() < p_blind:
                patient.retinopathy_state = "BLIND"
                patient.has_ever_retino = True
                patient.has_ever_blindness = True

        elif retino_state == "BLIND":
            cycle_cost += self._followup_increment(self.params.cost_retinopathy_followup_annual)
            patient.has_ever_blindness = True

        return cycle_cost

    def _step_nephropathy(self, patient: Patient, rng: np.random.Generator, micro_hr: float) -> float:
        """Evaluates Nephropathy Markov state transitions for 1 cycle."""
        cycle_cost = 0.0
        nephro_state = patient.nephropathy_state

        if nephro_state == "NORMAL":
            if patient.treated_diabetes and patient.treated_htn:
                p_inc = self.params.risk_nephro_treated_both
            elif patient.has_diabetes and patient.has_hypertension:
                p_inc = self.params.risk_nephro_undiag_both
            elif patient.treated_diabetes:
                p_inc = self.params.risk_nephro_treated_dm
            else:
                p_inc = self.params.risk_nephro_undiag_dm

            p_inc *= micro_hr
            if rng.random() < p_inc:
                patient.nephropathy_state = "MICRO"
                patient.has_ever_nephro = True

        elif nephro_state == "MICRO":
            cycle_cost += self._followup_increment(self.params.cost_nephropathy_outpatient)
            p_macro = self.params.prob_micro_to_macro * micro_hr
            p_esrd = self.params.prob_micro_to_esrd * micro_hr

            rand_val = rng.random()
            if rand_val < p_esrd:
                patient.nephropathy_state = "ESRD_DIALYSIS"
                patient.has_ever_nephro = True
                patient.has_ever_esrd = True
            elif rand_val < (p_esrd + p_macro):
                patient.nephropathy_state = "MACRO"
                patient.has_ever_nephro = True

        elif nephro_state == "MACRO":
            cycle_cost += self._followup_increment(self.params.cost_nephropathy_outpatient)
            p_esrd = self.params.prob_macro_to_esrd * micro_hr
            if rng.random() < p_esrd:
                patient.nephropathy_state = "ESRD_DIALYSIS"
                patient.has_ever_nephro = True
                patient.has_ever_esrd = True

        elif nephro_state == "ESRD_DIALYSIS":
            cycle_cost += self._followup_increment(self.params.cost_hemodialysis_per_session * 156)  # 156 annual sessions
            patient.has_ever_esrd = True
            # ESRD Mortality
            if rng.random() < self.params.mortality_esrd:
                patient.is_alive = False
                patient.cause_of_death = "ESRD Mortality"
                return cycle_cost
            
            # Renal Transplant Transition
            if rng.random() < self.params.prob_esrd_dialysis_to_transplant:
                patient.nephropathy_state = "ESRD_TRANSPLANT"
                patient.has_ever_esrd = True
                cycle_cost += self.params.cost_renal_transplant

        elif nephro_state == "ESRD_TRANSPLANT":
            cycle_cost += self._followup_increment(self.params.cost_nephropathy_outpatient) * 4
            patient.has_ever_esrd = True
            if rng.random() < self.params.mortality_esrd:
                patient.is_alive = False
                patient.cause_of_death = "ESRD Mortality"
                return cycle_cost

        return cycle_cost

    def _step_foot_ulcer(self, patient: Patient, rng: np.random.Generator, micro_hr: float) -> float:
        """Evaluates Foot Ulcer / Neuropathy Markov state transitions for 1 cycle."""
        cycle_cost = 0.0
        foot_state = patient.foot_state

        if foot_state == "NORMAL":
            if patient.treated_diabetes and patient.treated_htn:
                p_inc = self.params.risk_ulcer_treated_both
            elif patient.has_diabetes and patient.has_hypertension:
                p_inc = self.params.risk_ulcer_undiag_both
            elif patient.treated_diabetes:
                p_inc = self.params.risk_ulcer_treated_dm
            else:
                p_inc = self.params.risk_ulcer_undiag_dm

            p_inc *= micro_hr
            if rng.random() < p_inc:
                patient.foot_state = "SIMPLE_ULCER"
                patient.has_ever_foot_ulcer = True

        elif foot_state == "SIMPLE_ULCER":
            cycle_cost += self.params.cost_ulcer_medical
            patient.has_ever_foot_ulcer = True
            p_inf = self.params.prob_simple_to_infected_ulcer * micro_hr
            if rng.random() < p_inf:
                patient.foot_state = "INFECTED_ULCER"

        elif foot_state == "INFECTED_ULCER":
            cycle_cost += self._followup_increment(self.params.cost_infected_ulcer)
            patient.has_ever_foot_ulcer = True
            p_minor = self.params.prob_infected_to_minor_amp * micro_hr
            p_major = self.params.prob_infected_to_major_amp * micro_hr

            rand_val = rng.random()
            if rand_val < p_major:
                patient.foot_state = "MAJOR_AMP"
                patient.has_ever_amputation = True
                cycle_cost += self.params.cost_amputation_surgery
            elif rand_val < (p_major + p_minor):
                patient.foot_state = "MINOR_AMP"
                patient.has_ever_amputation = True
                cycle_cost += self.params.cost_amputation_surgery

        elif foot_state in ["MINOR_AMP", "MAJOR_AMP"]:
            cycle_cost += self.params.cost_ulcer_medical
            patient.has_ever_amputation = True

        return cycle_cost


    def _step_hypertension(self, patient: Patient, rng: np.random.Generator) -> None:
        """Evaluates onset of new hypertension for 1 cycle, using age-banded annual incidence
        (lancet parameters.csv 'Annual probability of developing hypertension'). One-directional,
        consistent with the microvascular/macrovascular states, which do not model regression either."""
        if not patient.has_hypertension:
            p_inc = self.params.get_hypertension_incidence(patient.age)
            if rng.random() < p_inc:
                patient.has_hypertension = True
                patient.diagnosed_htn = True
                patient.treated_htn = rng.random() < self.params.coverage_treatment_htn
                # Same event as treated_htn (this patient is actually on antihypertensive
                # treatment) -- also grants eligibility for treatment_hr_macro's hazard-ratio
                # benefit, symmetric with the screening-detected pathway (screening_decision_
                # tree.py). Applies in BOTH arms, since spontaneous onset/diagnosis happens
                # regardless of screening strategy.
                patient.ascvd_treatment_effective = patient.treated_htn

    def _step_macrovascular(self, patient: Patient, rng: np.random.Generator, stroke_hr: float, chd_hr: float) -> float:
        """Evaluates Stroke & MI acute event risks for 1 cycle."""
        cycle_cost = 0.0

        # Stroke Risk
        if patient.treated_diabetes and patient.treated_htn:
            p_stroke = self.params.risk_stroke_treated_both
        elif patient.has_diabetes and patient.has_hypertension:
            p_stroke = self.params.risk_stroke_undiag_both
        elif patient.treated_diabetes:
            p_stroke = self.params.risk_stroke_treated_dm
        else:
            p_stroke = self.params.risk_stroke_undiag_dm

        p_stroke *= stroke_hr
        if rng.random() < p_stroke:
            cycle_cost += self.params.cost_stroke_surgical
            if rng.random() < self.params.mortality_stroke_acute:
                patient.is_alive = False
                patient.cause_of_death = "Acute Stroke Mortality"
                return cycle_cost
            else:
                patient.has_stroke = True
                patient.has_survived_stroke = True
                patient.stroke_count += 1

        if patient.has_stroke or patient.has_survived_stroke:
            cycle_cost += self._followup_increment(self.params.cost_stroke_followup_annual)


        # CHD / MI Risk
        if patient.treated_diabetes and patient.treated_htn:
            p_mi = self.params.risk_chd_treated_both
        elif patient.has_diabetes and patient.has_hypertension:
            p_mi = self.params.risk_chd_undiag_both
        elif patient.treated_diabetes:
            p_mi = self.params.risk_chd_treated_dm
        else:
            p_mi = self.params.risk_chd_undiag_dm

        p_mi *= chd_hr
        if patient.has_survived_mi:
            p_mi += self.params.prob_post_mi_reinfarction

        if rng.random() < p_mi:
            cycle_cost += self.params.cost_mi_medical
            if rng.random() < self.params.mortality_mi_acute:
                patient.is_alive = False
                patient.cause_of_death = "Acute MI Mortality"
                return cycle_cost
            else:
                patient.has_mi = True
                patient.has_survived_mi = True
                patient.mi_count += 1

        if patient.has_survived_mi:
            cycle_cost += self._followup_increment(self.params.cost_mi_followup_annual)

        return cycle_cost

    def step_patient_one_cycle(self, patient: Patient, rng: np.random.Generator) -> Tuple[float, float]:
        """
        Advances patient by 1 annual cycle.
        Complication transition modules are drawn in a RANDOM SEQUENCE each year per patient to eliminate evaluation order bias.
        """
        if not patient.is_alive:
            patient.last_cycle_cost = 0.0
            patient.last_cycle_qaly = 0.0
            return (0.0, 0.0)

        # ---------------------------------------------------------------------
        # 1. MORTALITY CHECK (Background Mortality)
        # ---------------------------------------------------------------------
        bg_mortality = self.params.get_background_mortality(patient.age)
        if rng.random() < bg_mortality:
            patient.is_alive = False
            patient.cause_of_death = "Background Mortality"
            return (0.0, 0.0)

        # ---------------------------------------------------------------------
        # 1b. HYPERTENSION ONSET (age-banded annual incidence; affects this cycle's treatment
        #     cost and complication risk tiers below if newly acquired)
        # ---------------------------------------------------------------------
        self._step_hypertension(patient, rng)

        cycle_cost = 0.0

        # Base Treatment Cost for DM and HTN (if diagnosed & treated)
        if patient.treated_diabetes and patient.treated_htn:
            cycle_cost += self.params.cost_treat_both_public
        elif patient.treated_diabetes:
            cycle_cost += self.params.cost_treat_dm_public
        elif patient.treated_htn:
            cycle_cost += self.params.cost_treat_htn_public

        # Specific treatment hazard reduction multipliers per complication (Line 18 of Model Guide & UKPDS 38)
        # Microvascular screening treatment directly reduces microvascular progression
        retino_hr = self.strategy.treatment_hr_micro if patient.retino_under_treatment else 1.0
        nephro_hr = self.strategy.treatment_hr_micro if patient.nephro_under_treatment else 1.0
        foot_hr = self.strategy.treatment_hr_micro if patient.foot_under_treatment else 1.0
        
        # Antihypertensive treatment reduces macrovascular events (MI/Stroke) AND provides dual
        # microvascular protection for hypertensive patients (UKPDS 38 BMJ 1998;317:703-713).
        # Gated by ascvd_treatment_effective (did treatment actually START), NOT ascvd_under_treatment
        # (which only means "diagnosed" -- see screening_decision_tree.py's ASCVD screening block).
        # ascvd_treatment_effective is set symmetrically via BOTH diagnosis routes -- screening
        # detection (screening_decision_tree.py, gated by screening_htn_treatment_rate) AND
        # spontaneous/baseline diagnosis (_step_hypertension above and simulation.py's
        # initialize_cohort, both gated by coverage_treatment_htn) -- since the underlying
        # real-world event (patient actually on antihypertensive treatment) is identical
        # regardless of how the patient was diagnosed. Previously gated by ascvd_under_treatment
        # alone (screening pathway only), which granted this hazard-ratio benefit to every
        # screening-detected patient unconditionally regardless of whether treatment ever
        # actually started, AND never granted it at all to spontaneously-diagnosed treated
        # patients in either arm.
        bp_micro_hr = self.strategy.treatment_hr_macro if patient.ascvd_treatment_effective else 1.0
        macro_hr = self.strategy.treatment_hr_macro if patient.ascvd_treatment_effective else 1.0

        # Diabetes-duration hazard multiplier (CURES-calibrated; see parameters.py docstring on
        # *_duration_rr_per_year). Stroke and CHD/MI are calibrated separately -- a single shared
        # macrovascular coefficient could not simultaneously fit both cause-specific mortality targets
        # during fitting (see fit_duration_calibration.py). Uses duration BEFORE this cycle's increment,
        # consistent with age being incremented after risk evaluation below.
        duration_mult_micro = self.params.get_duration_multiplier(patient.diabetes_duration_years, self.params.microvascular_duration_rr_per_year)
        duration_mult_stroke = self.params.get_duration_multiplier(patient.diabetes_duration_years, self.params.stroke_duration_rr_per_year)
        duration_mult_chd = self.params.get_duration_multiplier(patient.diabetes_duration_years, self.params.chd_duration_rr_per_year)

        # Per-category base-rate scale factors (see parameters.py docstring on *_risk_scale). Left at 1.0
        # (no-op) by default; the CURES-fitted duration coefficients are applied without a scale
        # adjustment since they're only ever used by the separate CURES validation script, not the
        # main pipeline -- see parameters.py for why the two contexts are kept deliberately decoupled.
        retino_effective_hr = retino_hr * bp_micro_hr * duration_mult_micro * self.params.retino_risk_scale
        nephro_effective_hr = nephro_hr * bp_micro_hr * duration_mult_micro * self.params.nephro_risk_scale
        foot_effective_hr = foot_hr * bp_micro_hr * duration_mult_micro * self.params.foot_ulcer_risk_scale
        stroke_effective_hr = macro_hr * duration_mult_stroke * self.params.stroke_risk_scale
        chd_effective_hr = macro_hr * duration_mult_chd * self.params.chd_risk_scale

        # ---------------------------------------------------------------------
        # 2. RANDOMIZED COMPLICATION EVALUATION SEQUENCE (LINE 8 OF GUIDE)
        # ---------------------------------------------------------------------
        evaluators = [
            lambda p, r: self._step_retinopathy(p, r, retino_effective_hr),
            lambda p, r: self._step_nephropathy(p, r, nephro_effective_hr),
            lambda p, r: self._step_foot_ulcer(p, r, foot_effective_hr),
            lambda p, r: self._step_macrovascular(p, r, stroke_effective_hr, chd_effective_hr)
        ]



        # Draw a random permutation of evaluation order for this patient in this cycle
        indices = rng.permutation(len(evaluators))

        for idx in indices:
            if not patient.is_alive:
                break
            comp_cost = evaluators[idx](patient, rng)
            cycle_cost += comp_cost

        # ---------------------------------------------------------------------
        # 3. CALCULATE CYCLE UTILITY AND QALY
        # ---------------------------------------------------------------------
        if patient.is_alive:
            patient.age += 1.0
            patient.diabetes_duration_years += 1.0
            cycle_qaly = patient.calculate_current_utility(self.params)
        else:
            cycle_qaly = 0.0

        patient.last_cycle_cost = cycle_cost
        patient.last_cycle_qaly = cycle_qaly

        return (cycle_cost, cycle_qaly)
