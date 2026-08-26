import numpy as np
from typing import Dict, List, Any, Tuple, Optional

from dataclasses import dataclass, field
from .parameters import ModelParameters
from .patient import Patient
from .screening_decision_tree import ScreeningStrategy, DecisionTreeEvaluator
from .markov_models import MarkovEngine

@dataclass
class SimulationResults:
    strategy_name: str
    n_patients: int
    time_horizon: int
    mean_cost: float
    mean_qaly: float
    mean_screening_cost: float = 0.0
    discounted_costs_by_year: List[float] = field(default_factory=list)
    discounted_qalys_by_year: List[float] = field(default_factory=list)
    survivors_by_year: List[int] = field(default_factory=list)
    complication_counts: Dict[str, int] = field(default_factory=dict)
    individual_costs: List[float] = field(default_factory=list)
    individual_qalys: List[float] = field(default_factory=list)


@dataclass
class CostEffectivenessResult:
    baseline_strategy: str
    intervention_strategy: str
    mean_cost_baseline: float
    mean_cost_intervention: float
    mean_qaly_baseline: float
    mean_qaly_intervention: float
    incremental_cost: float
    incremental_qaly: float
    icer: float
    nmb: float
    nhb: float
    wtp_threshold: float
    is_cost_effective: bool


class MicrosimulationEngine:
    def __init__(self, params: ModelParameters):
        self.params = params

    def initialize_cohort(self, n_patients: int, rng: np.random.Generator, entry_year: int = 0, start_id: int = 0, mean_age: Optional[float] = None, initial_mean_duration: Optional[float] = None, age_sd: float = 10.7, seed: Optional[int] = None) -> List[Patient]:
        """
        Samples N baseline/incident individuals from truncated normal and binomial distributions.
        `rng` (vectorized, shared, sequential) draws only the demographic attributes below -- a
        fixed, outcome-independent number of draws per call, so it's safe to share across the
        whole cohort. `seed`, if given, additionally assigns each patient their OWN independent
        per-cycle disease/screening RNG streams (see Patient.rng_markov/rng_screening), derived
        from (seed, patient_id) via SeedSequence -- required so that one patient's data-dependent
        draw count (see Patient docstring) can never desynchronize another patient's sequence.
        """
        cohort = []
        # 50.6 is the empirical baseline cohort mean age (ICMR-INDIAB); independent of
        # params.start_age, which is the screening-program eligibility age, not a
        # demographic sampling parameter.
        target_age = mean_age if mean_age is not None else 50.6
        # age_sd defaults to 10.7 (empirical spread) everywhere; a near-zero value lets a caller
        # approximate a single-age point-mass cohort (e.g. Kaur/Chauhan/Prinja 2021's "100,000 people
        # aged 30 years old" source-model concordance check, which is not a distributed population).
        ages = rng.normal(target_age, age_sd, size=n_patients)
        ages = np.clip(ages, 25.0, 85.0)

        sexes = (rng.random(size=n_patients) < 0.677).astype(int)
        # Age-appropriate cross-sectional hypertension prevalence (not a flat age-30 rate) so patients
        # entering the cohort older than 30 start with realistic baseline hypertension comorbidity.
        htn_prevalence_by_patient = np.array([self.params.get_baseline_hypertension_prevalence(a) for a in ages])
        has_htn_array = rng.random(size=n_patients) < htn_prevalence_by_patient

        # Treatment coverage gates: being diagnosed with DM/HTN does not imply being treated for
        # it -- only coverage_treatment_dm/coverage_treatment_htn of diagnosed patients actually
        # receive treatment (see risk_*_undiag_* parameters, which model the remainder).
        treated_dm_array = rng.random(size=n_patients) < self.params.coverage_treatment_dm
        treated_htn_array = has_htn_array & (rng.random(size=n_patients) < self.params.coverage_treatment_htn)

        # Years since T2DM diagnosis at cohort entry. Defaults to 0 (simulation starts at diagnosis,
        # per the model's own design brief) unless a prevalent-cohort mean duration is supplied --
        # used by the external validation scripts to represent already-established cohorts like CURES.
        if initial_mean_duration is not None and initial_mean_duration > 0:
            durations = rng.uniform(0.0, 2.0 * initial_mean_duration, size=n_patients)
        else:
            durations = np.zeros(n_patients)

        for i in range(n_patients):
            p = Patient(
                patient_id=start_id + i,
                age=float(ages[i]),
                sex=int(sexes[i]),
                entry_year=entry_year,
                diabetes_duration_years=float(durations[i]),
                has_diabetes=True,
                has_hypertension=bool(has_htn_array[i]),
                diagnosed_diabetes=True,
                treated_diabetes=bool(treated_dm_array[i]),
                diagnosed_htn=bool(has_htn_array[i]),
                treated_htn=bool(treated_htn_array[i]),
                # Baseline-prevalent hypertensives who are treated get the SAME
                # ascvd_treatment_effective flag as a screening-detected-and-treated patient --
                # both represent the identical real-world event (this patient is actually on
                # antihypertensive treatment), so both should be eligible for treatment_hr_macro's
                # hazard-ratio benefit in markov_models.py. Previously this flag was only ever set
                # via the screening pathway, meaning spontaneously/baseline-treated patients in
                # EITHER arm never got this benefit at all -- an asymmetry with no clinical
                # justification (see markov_models.py's macrovascular hazard-ratio comment).
                ascvd_treatment_effective=bool(treated_htn_array[i])
            )
            if seed is not None:
                p.rng_markov = np.random.default_rng(np.random.SeedSequence([seed, p.patient_id, 1]))
                p.rng_screening = np.random.default_rng(np.random.SeedSequence([seed, p.patient_id, 2]))
            cohort.append(p)

        return cohort

    def run_simulation(self, strategy: ScreeningStrategy, n_patients: int = 5000, seed: int = 42, include_dynamic_incidence: bool = True, baseline_mean_age: Optional[float] = None, initial_mean_duration: Optional[float] = None, baseline_age_sd: float = 10.7) -> SimulationResults:
        """
        Runs complete microsimulation for a baseline cohort PLUS optional dynamic annual incident T2DM cohorts.
        """
        # rng_markov here is used ONLY for cohort-level vectorized demographic sampling in
        # initialize_cohort (age/sex/hypertension draws -- a fixed, outcome-independent count per
        # call, so safe to share). Per-cycle, per-patient disease/screening draws use each
        # patient's own independent RNG (Patient.rng_markov/rng_screening, assigned in
        # initialize_cohort via the seed= parameter below), not a shared stream -- see that
        # function's docstring for why.
        rng_markov = np.random.default_rng(seed)

        # Dynamic annual incident cohorts injected below are genuinely newly-diagnosed (duration=0
        # by construction); initial_mean_duration only applies to this baseline (entry_year=0) cohort,
        # representing a prevalent, already-diagnosed population at simulation start.
        cohort = self.initialize_cohort(n_patients, rng_markov, entry_year=0, start_id=0, mean_age=baseline_mean_age, initial_mean_duration=initial_mean_duration, age_sd=baseline_age_sd, seed=seed)

        dt_evaluator = DecisionTreeEvaluator(self.params, strategy)
        markov_engine = MarkovEngine(self.params, strategy)

        time_horizon = self.params.time_horizon
        discount_rate = self.params.discount_rate

        annual_discounted_costs = [0.0] * time_horizon
        annual_discounted_qalys = [0.0] * time_horizon
        survivors_per_year = [0] * time_horizon

        # Calculate annual new incident T2DM cohort size
        annual_inc_rate = getattr(self.params, 'annual_t2dm_incidence_rate', 0.00325)
        inc_cohort_size = max(1, int(round(n_patients * annual_inc_rate))) if include_dynamic_incidence else 0
        next_patient_id = n_patients

        for cycle in range(1, time_horizon + 1):
            discount_factor = 1.0 / ((1.0 + discount_rate) ** cycle)

            # OPTIONAL DYNAMIC INCIDENT COHORT INJECTION
            if include_dynamic_incidence and inc_cohort_size > 0:
                new_incidents = self.initialize_cohort(inc_cohort_size, rng_markov, entry_year=cycle, start_id=next_patient_id, mean_age=baseline_mean_age, seed=seed)
                next_patient_id += inc_cohort_size
                cohort.extend(new_incidents)

            alive_count = 0

            for patient in cohort:
                if not patient.is_alive:
                    continue

                # Screening Step (uses this patient's own independent screening RNG stream --
                # NOT the shared rng_screening, so this patient's draw count can never
                # desynchronize any other patient's sequence; see Patient.rng_screening docstring)
                screening_cost = dt_evaluator.evaluate_patient_screening(patient, cycle, patient.rng_screening)

                # Markov Advancement Step (uses this patient's own independent Markov RNG stream --
                # see Patient.rng_markov docstring)
                markov_cost, cycle_qaly = markov_engine.step_patient_one_cycle(patient, patient.rng_markov)

                # Cost & QALY Accumulation
                total_cycle_cost = screening_cost + markov_cost

                discounted_c = total_cycle_cost * discount_factor
                discounted_q = cycle_qaly * discount_factor

                patient.total_cost += discounted_c
                patient.total_qaly += discounted_q
                patient.total_screening_cost += screening_cost * discount_factor

                annual_discounted_costs[cycle - 1] += discounted_c
                annual_discounted_qalys[cycle - 1] += discounted_q

                if patient.is_alive:
                    alive_count += 1

            survivors_per_year[cycle - 1] = alive_count

        # Normalize metrics per initial cohort size for clear cost-effectiveness comparison
        indiv_costs = [p.total_cost for p in cohort]
        indiv_qalys = [p.total_qaly for p in cohort]

        # Compile detailed stage-wise complication & mortality counts
        complications_count = {
            # Retinopathy Stages
            "retino_npdr": 0,
            "retino_pdr_me": 0,
            "retinopathy_total": 0,
            "blindness": 0,
            "ever_retinopathy": 0,
            "ever_blindness": 0,
            
            # Nephropathy Stages
            "nephro_micro": 0,
            "nephro_macro": 0,
            "nephropathy_total": 0,
            "esrd": 0,
            "esrd_deaths": 0,
            "ever_nephropathy": 0,
            "ever_esrd": 0,
            
            # Foot Ulcer / Neuropathy Stages
            "foot_simple_ulcer": 0,
            "foot_infected_ulcer": 0,
            "foot_ulcer_total": 0,
            "amputation": 0,
            "ever_foot_ulcer": 0,
            "ever_amputation": 0,
            
            # Macrovascular Events & Mortality
            "mi": 0,
            "mi_deaths": 0,
            "stroke": 0,
            "stroke_deaths": 0,
            "cvd_deaths": 0,
            "ever_mi": 0,
            "ever_stroke": 0,
            "deaths": 0
        }

        # Evaluate only the initial prevalent baseline cohort (entry_year == 0) for 30-year cumulative incidence
        base_cohort_0 = [p for p in cohort if p.entry_year == 0]

        for p in cohort:
            if not p.is_alive:
                complications_count["deaths"] += 1
                if p.cause_of_death == "Acute Stroke Mortality":
                    complications_count["stroke_deaths"] += 1
                    complications_count["cvd_deaths"] += 1
                elif p.cause_of_death == "Acute MI Mortality":
                    complications_count["mi_deaths"] += 1
                    complications_count["cvd_deaths"] += 1
                elif p.cause_of_death == "ESRD Mortality":
                    complications_count["esrd_deaths"] += 1
                    # ESRD mortality is renal mortality, not CVD mortality

            # Retinopathy Stage Breakdown
            if p.retinopathy_state == "NPDR":
                complications_count["retino_npdr"] += 1
                complications_count["retinopathy_total"] += 1
            elif p.retinopathy_state in ["PDR", "ME"]:
                complications_count["retino_pdr_me"] += 1
                complications_count["retinopathy_total"] += 1
            elif p.retinopathy_state == "BLIND":
                complications_count["blindness"] += 1

            # Nephropathy Stage Breakdown
            if p.nephropathy_state == "MICRO":
                complications_count["nephro_micro"] += 1
                complications_count["nephropathy_total"] += 1
            elif p.nephropathy_state == "MACRO":
                complications_count["nephro_macro"] += 1
                complications_count["nephropathy_total"] += 1
            elif p.nephropathy_state in ["ESRD_DIALYSIS", "ESRD_TRANSPLANT"]:
                complications_count["esrd"] += 1

            # Foot Ulcer Stage Breakdown
            if p.foot_state == "SIMPLE_ULCER":
                complications_count["foot_simple_ulcer"] += 1
                complications_count["foot_ulcer_total"] += 1
            elif p.foot_state == "INFECTED_ULCER":
                complications_count["foot_infected_ulcer"] += 1
                complications_count["foot_ulcer_total"] += 1
            elif p.foot_state in ["MINOR_AMP", "MAJOR_AMP"]:
                complications_count["amputation"] += 1

            # Stroke & MI Events
            if p.has_survived_mi or p.has_mi:
                complications_count["mi"] += 1
            if p.has_survived_stroke or p.has_stroke:
                complications_count["stroke"] += 1

        # Cumulative lifetime ever-developed event counts across baseline prevalent cohort
        for p in base_cohort_0:
            if getattr(p, 'has_ever_retino', False) or p.retinopathy_state != 'NORMAL':
                complications_count["ever_retinopathy"] += 1
            if getattr(p, 'has_ever_blindness', False) or p.retinopathy_state == 'BLIND':
                complications_count["ever_blindness"] += 1
            if getattr(p, 'has_ever_nephro', False) or p.nephropathy_state != 'NORMAL':
                complications_count["ever_nephropathy"] += 1
            if getattr(p, 'has_ever_esrd', False) or p.nephropathy_state in ['ESRD_DIALYSIS', 'ESRD_TRANSPLANT']:
                complications_count["ever_esrd"] += 1
            if getattr(p, 'has_ever_foot_ulcer', False) or p.foot_state != 'NORMAL':
                complications_count["ever_foot_ulcer"] += 1
            if getattr(p, 'has_ever_amputation', False) or p.foot_state in ['MINOR_AMP', 'MAJOR_AMP']:
                complications_count["ever_amputation"] += 1
            if p.has_mi or p.has_survived_mi:
                complications_count["ever_mi"] += 1
            if p.has_stroke or p.has_survived_stroke:
                complications_count["ever_stroke"] += 1

        mean_cost = sum(indiv_costs) / n_patients
        mean_qaly = sum(indiv_qalys) / n_patients
        mean_screening_cost = sum(p.total_screening_cost for p in cohort) / n_patients


        return SimulationResults(
            strategy_name=strategy.name,
            n_patients=n_patients,
            time_horizon=time_horizon,
            mean_cost=mean_cost,
            mean_qaly=mean_qaly,
            mean_screening_cost=mean_screening_cost,
            discounted_costs_by_year=[c / n_patients for c in annual_discounted_costs],
            discounted_qalys_by_year=[q / n_patients for q in annual_discounted_qalys],
            survivors_by_year=survivors_per_year,
            complication_counts=complications_count,
            individual_costs=indiv_costs,
            individual_qalys=indiv_qalys
        )


    def evaluate_cost_effectiveness(self,
                                   baseline_res: SimulationResults,
                                   intervention_res: SimulationResults) -> CostEffectivenessResult:
        """
        Calculates ICER, Net Monetary Benefit (NMB), and Net Health Benefit (NHB).
        """
        inc_cost = intervention_res.mean_cost - baseline_res.mean_cost
        inc_qaly = intervention_res.mean_qaly - baseline_res.mean_qaly

        wtp = self.params.wtp_threshold
        icer = inc_cost / inc_qaly if inc_qaly != 0 else float('inf')
        nmb = (wtp * inc_qaly) - inc_cost
        nhb = inc_qaly - (inc_cost / wtp) if wtp > 0 else 0.0
        # NMB > 0 is necessary AND sufficient for cost-effectiveness across all four cost/QALY quadrants
        # (dominant, dominated, and both standard cases) -- the previous "or icer <= wtp" clause was both
        # redundant in the standard case (nmb>0 already implies icer<wtp there) and actively wrong in the
        # dominated case (cost up, QALY down): ICER is negative there too, so "icer <= wtp" was trivially
        # true for any positive wtp and mislabeled dominated strategies as cost-effective.
        is_ce = nmb > 0

        return CostEffectivenessResult(
            baseline_strategy=baseline_res.strategy_name,
            intervention_strategy=intervention_res.strategy_name,
            mean_cost_baseline=baseline_res.mean_cost,
            mean_cost_intervention=intervention_res.mean_cost,
            mean_qaly_baseline=baseline_res.mean_qaly,
            mean_qaly_intervention=intervention_res.mean_qaly,
            incremental_cost=inc_cost,
            incremental_qaly=inc_qaly,
            icer=icer,
            nmb=nmb,
            nhb=nhb,
            wtp_threshold=wtp,
            is_cost_effective=is_ce
        )

