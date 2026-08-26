from dataclasses import dataclass, field
from typing import Optional

@dataclass
class Patient:
    patient_id: int
    age: float = 50.0
    sex: int = 0  # 0: Male, 1: Female
    entry_year: int = 0  # 0: Baseline prevalent cohort, >0: Dynamic annual incident cohort
    diabetes_duration_years: float = 0.0  # years since T2DM diagnosis at simulation entry; increments each cycle
    is_alive: bool = True
    cause_of_death: str = ""

    # Primary Metabolic Conditions
    has_prediabetes: bool = False
    has_diabetes: bool = True
    has_hypertension: bool = False
    
    # Diagnosis & Treatment Flags
    diagnosed_diabetes: bool = True
    treated_diabetes: bool = True
    diagnosed_htn: bool = False
    treated_htn: bool = False

    # Microvascular Complication Markov States
    retinopathy_state: str = "NORMAL"        # NORMAL, NPDR, PDR, ME, BLIND
    nephropathy_state: str = "NORMAL"        # NORMAL, MICRO, MACRO, ESRD_DIALYSIS, ESRD_TRANSPLANT, ESRD_MEDICAL
    foot_state: str = "NORMAL"               # NORMAL, SIMPLE_ULCER, INFECTED_ULCER, MINOR_AMP, MAJOR_AMP

    # Macrovascular & Acute Complications
    has_mi: bool = False
    has_survived_mi: bool = False
    has_stroke: bool = False
    has_survived_stroke: bool = False
    has_heart_failure: bool = False
    mi_count: int = 0
    stroke_count: int = 0

    # Lifetime Ever-Developed Complication Flags (for Cumulative Incidence Tracking)
    has_ever_retino: bool = False
    has_ever_blindness: bool = False
    has_ever_nephro: bool = False
    has_ever_esrd: bool = False
    has_ever_foot_ulcer: bool = False
    has_ever_amputation: bool = False

    # Decision Tree Screening Status per Complication

    # Retinopathy
    retino_screened_tp: bool = False
    retino_under_treatment: bool = False
    retino_fp_cooldown: int = 0

    # Nephropathy
    nephro_screened_tp: bool = False
    nephro_under_treatment: bool = False
    nephro_fp_cooldown: int = 0

    # Foot / Neuropathy
    foot_screened_tp: bool = False
    foot_under_treatment: bool = False
    foot_fp_cooldown: int = 0

    # ASCVD Risk Screening
    ascvd_screened_tp: bool = False
    ascvd_under_treatment: bool = False
    # Whether a TP-detected patient's treatment actually STARTS (vs. merely being detected/
    # diagnosed) -- gates treatment_hr_macro's hazard-ratio risk reduction in markov_models.py.
    # Kept separate from ascvd_under_treatment, which continues to mean "diagnosed, exempt from
    # further ASCVD re-screening" only (matching retino/nephro/foot's _under_treatment
    # convention) -- see screening_decision_tree.py's ASCVD screening block for why these two
    # needed to be split apart.
    ascvd_treatment_effective: bool = False
    ascvd_fp_cooldown: int = 0

    # Cumulative Health Economics Tracking
    total_cost: float = 0.0
    total_qaly: float = 0.0
    total_screening_cost: float = 0.0  # discounted screening-test cost only, subset of total_cost
    
    # Single Cycle Tracking
    last_cycle_cost: float = 0.0
    last_cycle_qaly: float = 0.0

    # Per-patient independent RNG streams (assigned at cohort initialization; NOT the shared
    # per-simulation rng_markov/rng_screening). Each patient's disease/screening draw sequence
    # depends only on (base seed, patient_id), never on other patients' outcomes -- this prevents
    # cascading desynchronization: several Markov branches consume a variable number of draws
    # depending on outcome (e.g. an ESRD-dialysis mortality check only draws again for the
    # transplant check if the patient survives; a background-mortality death short-circuits the
    # entire cycle). With one shared sequential stream, any such divergence between two compared
    # strategies shifts every subsequent patient's draws out of sync, breaking the common-random-
    # numbers pairing the model's incremental comparisons depend on. See debugging session report
    # for the investigation that found this.
    rng_markov: object = field(default=None, repr=False, compare=False)
    rng_screening: object = field(default=None, repr=False, compare=False)

    def calculate_current_utility(self, params) -> float:
        """
        Calculates health utility decrement additively from baseline/state utility values.
        """
        if not self.is_alive:
            return 0.0

        # Start with baseline state utility
        if self.has_diabetes and self.has_hypertension:
            utility = params.utility_dm_htn
        elif self.has_diabetes:
            utility = params.utility_uncomplicated_dm
        elif self.has_hypertension:
            utility = params.utility_uncomplicated_htn
        else:
            utility = params.utility_healthy

        # Apply decrements/minimum state utilities for active complications
        # Retinopathy
        if self.retinopathy_state == "BLIND":
            utility = min(utility, params.utility_blindness)
        elif self.retinopathy_state == "ME":
            utility = min(utility, params.utility_macular_edema)
        elif self.retinopathy_state in ["NPDR", "PDR"]:
            utility = min(utility, params.utility_npdr)

        # Nephropathy
        if self.nephropathy_state == "ESRD_DIALYSIS":
            utility = min(utility, params.utility_esrd_dialysis)
        elif self.nephropathy_state == "ESRD_TRANSPLANT":
            utility = min(utility, params.utility_esrd_transplant)
        elif self.nephropathy_state in ["MICRO", "MACRO", "ESRD_MEDICAL"]:
            utility = min(utility, params.utility_microalbuminuria)

        # Foot Ulcer / Neuropathy
        if self.foot_state == "MAJOR_AMP":
            utility = min(utility, params.utility_major_amp)
        elif self.foot_state == "MINOR_AMP":
            utility = min(utility, params.utility_minor_amp)
        elif self.foot_state == "INFECTED_ULCER":
            utility = min(utility, params.utility_infected_ulcer)
        elif self.foot_state == "SIMPLE_ULCER":
            utility = min(utility, params.utility_simple_ulcer)

        # Macrovascular
        if self.has_heart_failure:
            utility = min(utility, params.utility_heart_failure)
        if self.has_stroke:
            utility = min(utility, params.utility_stroke)
        if self.has_mi:
            utility = min(utility, params.utility_mi)
        elif self.has_survived_mi:
            utility = min(utility, params.utility_survived_mi)

        return max(0.0, utility)
