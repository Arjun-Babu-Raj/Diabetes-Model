"""
Diabetes Complications CEA Platform (Streamlit)

A self-contained Streamlit front-end for the thesis's actual individual-level
Markov microsimulation engine (`diabetes_engine/`) -- no separate backend server,
so this deploys directly on Streamlit Community Cloud from this repo alone.

This replaces an earlier standalone prototype that used its own hardcoded, generic
literature parameters (Rachapelle et al. 2013, UKPDS, generic Prinja costing) and a
simple cohort Markov model disconnected from the thesis. Every number here comes
from the same `diabetes_engine` package used to produce the thesis's own results:
primary-survey-reconciled HSUV/cost parameters (Bayesian posterior blending this
study's 109-patient survey with Brar et al. 2023), Kaur/Chauhan/Prinja (2021) risk
equations, CURES-159/CURES-150 external validation, and the India-specific
willingness-to-pay threshold (Chugh et al. 2025).
"""

import os
import json

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from diabetes_engine.parameters import load_parameters_from_csv
from diabetes_engine.screening_decision_tree import ScreeningStrategy
from diabetes_engine.simulation import MicrosimulationEngine
from diabetes_engine.psa import ProbabilisticSensitivityAnalysis
from diabetes_engine.utils import generate_summary_report

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "data", "lancet parameters.csv")
RESULTS_JSON_PATH = os.path.join(BASE_DIR, "results", "full_analysis_results.json")

FREQ_OPTIONS = [1, 2, 3, 5, 10]
PER_COMP_FREQ_OPTIONS = list(range(1, 11))  # full 1-10yr grid -- the optimized bundle uses 8yr

COMPLICATIONS_META = [
    ("Retinopathy Screening", "cost_test_retinopathy", "retinopathy", "Face-to-face ophthalmoscopy"),
    ("Nephropathy Screening", "cost_test_nephropathy", "nephropathy", "Urine albumin-creatinine ratio"),
    ("Foot Ulcer / Neuropathy", "cost_test_foot_ulcer", "foot", "10g Semmes-Weinstein monofilament"),
    ("ASCVD Risk Assessment", "cost_test_ascvd", "ascvd", "WHO/ISH SEAR-D (non-lab)"),
]

STAGE_META = [
    ("Retinopathy", "Early Stage (NPDR)", "retino_npdr", "retino_npdr", "Early stage detection; managed effectively before vision-threatening loss"),
    ("Retinopathy", "Advanced Stage (PDR / Macular Edema)", "retino_pdr_me", "retino_pdr_me", "Laser therapy intervention halts progression"),
    ("Retinopathy", "End-Stage Disability (Blindness)", "blindness", "blindness", "Major permanent disability prevented via early screening"),
    ("Nephropathy", "Early Stage (Microalbuminuria)", "nephro_micro", "nephro_micro", "Incipient renal disease detected; treated with ACEi/ARB"),
    ("Nephropathy", "Advanced Stage (Macroalbuminuria)", "nephro_macro", "nephro_macro", "Overt proteinuria managed to delay renal failure"),
    ("Nephropathy", "End-Stage Disease (ESRD / Dialysis / Transplant)", "esrd", "esrd", "Prevented high-cost hemodialysis & transplant surgeries"),
    ("Foot / Neuropathy", "Early Stage (Simple DFU)", "foot_simple_ulcer", "foot_simple_ulcer", "Early ulcer identified & podiatric care initiated"),
    ("Foot / Neuropathy", "Advanced Stage (Infected DFU)", "foot_infected_ulcer", "foot_infected_ulcer", "Infection controlled before tissue necrosis"),
    ("Foot / Neuropathy", "End-Stage Surgical Loss (Amputation)", "amputation", "amputation", "Prevented minor & major limb loss procedures"),
    ("Cardiovascular", "Non-Fatal Stroke Events", "stroke", "stroke", "Non-fatal stroke occurrences (survived stroke)"),
    ("Cardiovascular", "Acute Stroke Deaths (Fatal Stroke)", "stroke_deaths", "stroke_deaths", "Fatal stroke events avoided via ASCVD screening & HTN treatment"),
    ("Cardiovascular", "Non-Fatal MI Events", "mi", "mi", "Non-fatal myocardial infarction occurrences (survived MI)"),
    ("Cardiovascular", "Acute MI Deaths (Fatal MI)", "mi_deaths", "mi_deaths", "Fatal MI events avoided via ASCVD screening & HTN treatment"),
    ("Mortality & Survival", "Total CVD Deaths (Stroke + MI)", "cvd_deaths", "cvd_deaths", "Fatal stroke and MI deaths prevented (ESRD deaths counted separately)"),
    ("Mortality & Survival", "All-Cause Total Mortality (Horizon)", "deaths", "deaths", "Overall cumulative deaths over the simulated time horizon"),
]

PARAM_CATEGORIES = [
    ("Complication Screening Performance & Unit Costs", [
        ("cost_test_retinopathy", "Retinopathy Screening Test Unit Cost", "Rs"),
        ("sens_retinopathy", "Retinopathy Screening Sensitivity", "fraction"),
        ("spec_retinopathy", "Retinopathy Screening Specificity", "fraction"),
        ("cost_test_nephropathy", "Nephropathy Screening Test Unit Cost", "Rs"),
        ("sens_nephropathy", "Nephropathy Screening Sensitivity", "fraction"),
        ("spec_nephropathy", "Nephropathy Screening Specificity", "fraction"),
        ("cost_test_foot_ulcer", "Foot Ulcer Screening Test Unit Cost", "Rs"),
        ("sens_foot_ulcer", "Foot Ulcer Screening Sensitivity", "fraction"),
        ("spec_foot_ulcer", "Foot Ulcer Screening Specificity", "fraction"),
        ("cost_test_ascvd", "ASCVD Risk Screening Test Unit Cost", "Rs"),
        ("sens_ascvd", "ASCVD Risk Screening Sensitivity", "fraction"),
        ("spec_ascvd", "ASCVD Risk Screening Specificity", "fraction"),
    ]),
    ("Epidemiology & Model Settings", [
        ("discount_rate", "Annual Discount Rate", "fraction"),
        ("wtp_threshold", "Willingness-To-Pay Threshold", "Rs/QALY"),
        ("start_age", "Baseline Start Age", "years"),
        ("prev_diabetes", "T2DM Baseline Prevalence", "fraction"),
        ("prev_prediabetes", "Prediabetes Prevalence", "fraction"),
        ("prev_hypertension", "Hypertension Prevalence", "fraction"),
        ("annual_t2dm_incidence_rate", "Annual T2DM Incident Rate", "fraction/yr"),
    ]),
    ("Complication Risks (Annual Probabilities)", [
        ("risk_retino_treated_dm", "Retinopathy Risk (Treated DM)", "annual prob"),
        ("risk_retino_undiag_dm", "Retinopathy Risk (Undiagnosed DM)", "annual prob"),
        ("risk_stroke_treated_dm", "Stroke Risk (Treated DM)", "annual prob"),
        ("risk_stroke_undiag_dm", "Stroke Risk (Undiagnosed DM)", "annual prob"),
        ("risk_nephro_treated_dm", "Nephropathy Risk (Treated DM)", "annual prob"),
        ("risk_nephro_undiag_dm", "Nephropathy Risk (Undiagnosed DM)", "annual prob"),
        ("risk_ulcer_treated_dm", "Foot Ulcer Risk (Treated DM)", "annual prob"),
        ("risk_ulcer_undiag_dm", "Foot Ulcer Risk (Undiagnosed DM)", "annual prob"),
        ("risk_chd_treated_dm", "MI / CHD Risk (Treated DM)", "annual prob"),
        ("risk_chd_undiag_dm", "MI / CHD Risk (Undiagnosed DM)", "annual prob"),
    ]),
    ("Health Utilities & QALY Weights", [
        ("utility_uncomplicated_dm", "Uncomplicated Diabetes Utility", "utility"),
        ("utility_uncomplicated_htn", "Uncomplicated Hypertension Utility", "utility"),
        ("utility_dm_htn", "Diabetes + Hypertension Utility", "utility"),
        ("utility_npdr", "Retinopathy Utility", "utility"),
        ("utility_blindness", "Blindness Utility", "utility"),
        ("utility_stroke", "Stroke Utility", "utility"),
        ("utility_mi", "MI Utility", "utility"),
        ("utility_esrd_dialysis", "ESRD Dialysis Utility", "utility"),
        ("utility_infected_ulcer", "Infected Foot Ulcer Utility", "utility"),
        ("utility_major_amp", "Major Amputation Utility", "utility"),
    ]),
    ("Treatment & Intervention Costs (Rs)", [
        ("cost_treat_dm_public", "Annual DM Treatment Cost (Public)", "Rs"),
        ("cost_laser_treatment", "Retinopathy Laser Procedure Cost", "Rs"),
        ("cost_mi_medical", "Acute MI Medical Management Cost", "Rs"),
        ("cost_stroke_surgical", "Acute Stroke Surgery Cost", "Rs"),
        ("cost_hemodialysis_per_session", "Dialysis Session Cost", "Rs"),
        ("cost_renal_transplant", "Renal Transplant Surgery Cost", "Rs"),
    ]),
]

STRUCTURAL_ASSUMPTIONS = [
    ("Complications never regress", "Once a patient progresses to a more severe Markov state, they cannot move back to a milder one -- disease progression is treated as unidirectional, consistent with the irreversible nature of these complications."),
    ("Discrete annual cycles, not continuous time", "All \"annual probability\" parameters are cycle probabilities. Age, duration, and complication states update once per one-year cycle, not continuously."),
    ("Screening benefit = one fixed hazard ratio per class", "The clinical benefit of screening is modelled as a single hazard ratio applied to progression risk once a patient's treatment has actually started -- applied symmetrically whether that treatment began via screening detection or spontaneous/routine diagnosis."),
    ("Costs and QALYs are additive and discounted per cycle", "Each cycle's cost/QALY contribution is discounted at the annual discount rate, accumulated per patient over the full time horizon, then averaged across the simulated cohort."),
    ("Complications/comorbidities evaluated in randomized order each cycle", "So that no single condition systematically accumulates disproportionate risk purely from evaluation order within a cycle."),
    ("Screening-detected and spontaneously-diagnosed patients follow the same treatment-effect pathway", "The model does not assume screening produces a different biological treatment effect -- only that it changes WHEN a patient starts treatment, hence WHETHER the treatment hazard ratio applies for a given cycle."),
]

PRESETS = {
    "standard_care": dict(label="Standard Care (No Screening)"),
    "annual_bundle": dict(label="Annual Bundle (All 4, Every Year)"),
    "frequency_optimized": dict(label="Frequency-Optimized Bundle"),
}


@st.cache_resource
def load_base_params():
    return load_parameters_from_csv(CSV_PATH)


@st.cache_data
def load_validation_data():
    if not os.path.exists(RESULTS_JSON_PATH):
        return None
    with open(RESULTS_JSON_PATH, encoding="utf-8") as f:
        return json.load(f)


def init_state():
    defaults = dict(
        active_strategy="annual_bundle",
        n_patients=3000,
        time_horizon=30,
        wtp_threshold=212307.0,
        annual_incidence_rate=0.00325,
        screening_interval=1,
        per_complication_freq=False,
        interval_retino=1, interval_nephro=1, interval_foot=1, interval_ascvd=1,
        screen_retinopathy=True, screen_nephropathy=True, screen_foot=True, screen_ascvd=True,
        treatment_hr_micro=0.75, treatment_hr_macro=0.85,
        cost_test_retinopathy=263.94, cost_test_nephropathy=534.0,
        cost_test_foot=100.0, cost_test_ascvd=81.09,
        sens_retino=0.65, spec_retino=0.97,
        sens_nephro=0.975, spec_nephro=0.95,
        sens_foot=0.53, spec_foot=0.88,
        sens_ascvd=0.865, spec_ascvd=0.903,
        results=None, psa_results=None,
    )
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def apply_preset(name):
    st.session_state.active_strategy = name
    st.session_state.per_complication_freq = False
    if name == "standard_care":
        st.session_state.screen_retinopathy = False
        st.session_state.screen_nephropathy = False
        st.session_state.screen_foot = False
        st.session_state.screen_ascvd = False
    elif name == "annual_bundle":
        st.session_state.screen_retinopathy = True
        st.session_state.screen_nephropathy = True
        st.session_state.screen_foot = True
        st.session_state.screen_ascvd = True
        st.session_state.screening_interval = 1
    elif name == "frequency_optimized":
        st.session_state.screen_retinopathy = True
        st.session_state.screen_nephropathy = True
        st.session_state.screen_foot = True
        st.session_state.screen_ascvd = True
        st.session_state.per_complication_freq = True
        st.session_state.interval_retino = 8
        st.session_state.interval_nephro = 8
        st.session_state.interval_foot = 5
        st.session_state.interval_ascvd = 1


def build_params():
    params = load_parameters_from_csv(CSV_PATH)
    params.wtp_threshold = float(st.session_state.wtp_threshold)
    params.time_horizon = int(st.session_state.time_horizon)
    params.annual_t2dm_incidence_rate = float(st.session_state.annual_incidence_rate)
    params.cost_test_retinopathy = float(st.session_state.cost_test_retinopathy)
    params.cost_test_nephropathy = float(st.session_state.cost_test_nephropathy)
    params.cost_test_foot_ulcer = float(st.session_state.cost_test_foot)
    params.cost_test_ascvd = float(st.session_state.cost_test_ascvd)
    return params


def build_strategies():
    s = st.session_state
    pc = s.per_complication_freq
    base_strat = ScreeningStrategy(
        name="Standard Care (No Systematic Screening)",
        screening_interval=0,
        screen_retinopathy=False, screen_nephropathy=False,
        screen_foot=False, screen_ascvd=False,
    )
    inter_strat = ScreeningStrategy(
        name=f"Screening Every {s.screening_interval} Year(s)",
        screening_interval=int(s.screening_interval),
        screening_interval_retino=int(s.interval_retino) if pc else None,
        screening_interval_nephro=int(s.interval_nephro) if pc else None,
        screening_interval_foot=int(s.interval_foot) if pc else None,
        screening_interval_ascvd=int(s.interval_ascvd) if pc else None,
        screen_retinopathy=s.screen_retinopathy,
        screen_nephropathy=s.screen_nephropathy,
        screen_foot=s.screen_foot,
        screen_ascvd=s.screen_ascvd,
        sens_retino=float(s.sens_retino), spec_retino=float(s.spec_retino),
        sens_nephro=float(s.sens_nephro), spec_nephro=float(s.spec_nephro),
        sens_foot=float(s.sens_foot), spec_foot=float(s.spec_foot),
        sens_ascvd=float(s.sens_ascvd), spec_ascvd=float(s.spec_ascvd),
        treatment_hr_micro=float(s.treatment_hr_micro),
        treatment_hr_macro=float(s.treatment_hr_macro),
    )
    return base_strat, inter_strat


def comp_interval(comp_type):
    s = st.session_state
    if not s.per_complication_freq:
        return int(s.screening_interval)
    return int({"retinopathy": s.interval_retino, "nephropathy": s.interval_nephro,
                "foot": s.interval_foot, "ascvd": s.interval_ascvd}[comp_type])


def run_headroom(engine, params, res_base, n_patients):
    s = st.session_state
    enabled_map = {"retinopathy": s.screen_retinopathy, "nephropathy": s.screen_nephropathy,
                   "foot": s.screen_foot, "ascvd": s.screen_ascvd}
    rows = []
    for label, param_key, comp_type, _ in COMPLICATIONS_META:
        current_cost = getattr(params, param_key)
        enabled = enabled_map[comp_type]
        if not enabled:
            rows.append(dict(test_name=label, enabled=False, base_cost=current_cost,
                              max_headroom_cost=0.0, headroom_margin=0.0, is_cost_effective=False))
            continue
        interval = comp_interval(comp_type)
        single_strat = ScreeningStrategy(
            name=f"Single Test: {label}", screening_interval=interval,
            screen_retinopathy=(comp_type == "retinopathy"),
            screen_nephropathy=(comp_type == "nephropathy"),
            screen_foot=(comp_type == "foot"),
            screen_ascvd=(comp_type == "ascvd"),
            sens_retino=float(s.sens_retino), spec_retino=float(s.spec_retino),
            sens_nephro=float(s.sens_nephro), spec_nephro=float(s.spec_nephro),
            sens_foot=float(s.sens_foot), spec_foot=float(s.spec_foot),
            sens_ascvd=float(s.sens_ascvd), spec_ascvd=float(s.spec_ascvd),
            treatment_hr_micro=float(s.treatment_hr_micro),
            treatment_hr_macro=float(s.treatment_hr_macro),
        )
        res_single = engine.run_simulation(single_strat, n_patients=n_patients, seed=42)
        single_ce = engine.evaluate_cost_effectiveness(res_base, res_single)
        nmb_single = single_ce.nmb
        test_cycles = max(1.0, (params.time_horizon / interval))
        if nmb_single > 0:
            estimated_headroom = current_cost + (nmb_single / test_cycles)
        else:
            estimated_headroom = max(0.0, current_cost + (nmb_single / test_cycles))
        margin = max(0.0, estimated_headroom - current_cost)
        rows.append(dict(test_name=label, enabled=True, base_cost=float(current_cost),
                          max_headroom_cost=float(estimated_headroom), headroom_margin=float(margin),
                          is_cost_effective=float(nmb_single) > 0))
    return rows


def run_analysis():
    s = st.session_state
    params = build_params()
    base_strat, inter_strat = build_strategies()
    engine = MicrosimulationEngine(params)

    n_patients = int(s.n_patients)
    res_base = engine.run_simulation(base_strat, n_patients=n_patients, seed=42)
    res_inter = engine.run_simulation(inter_strat, n_patients=n_patients, seed=42)
    ce_res = engine.evaluate_cost_effectiveness(res_base, res_inter)

    headroom = run_headroom(engine, params, res_base, n_patients)

    stage_rows = []
    for system, stage, base_key, inter_key, note in STAGE_META:
        b = res_base.complication_counts.get(base_key, 0)
        i = res_inter.complication_counts.get(inter_key, 0)
        stage_rows.append(dict(system=system, stage=stage, baseline=b, intervention=i, diff=i - b, note=note))

    wtp_range = np.linspace(50000, 500000, 46)
    indifference = [dict(wtp=float(w),
                          nmb=float(w * ce_res.incremental_qaly - ce_res.incremental_cost),
                          nhb=float(ce_res.incremental_qaly - (ce_res.incremental_cost / w) if w > 0 else 0))
                    for w in wtp_range]

    report_text = generate_summary_report(ce_res, res_base, res_inter, None)

    st.session_state.results = dict(
        ce=ce_res, res_base=res_base, res_inter=res_inter,
        headroom=headroom, stage_rows=stage_rows, indifference=indifference,
        report_text=report_text,
    )
    st.session_state.psa_results = None


def run_psa(n_iterations, n_patients_per_iter):
    params = build_params()
    base_strat, inter_strat = build_strategies()
    psa = ProbabilisticSensitivityAnalysis(params)
    psa_res = psa.run_psa(base_strat, inter_strat, n_iterations=n_iterations,
                           n_patients_per_iter=n_patients_per_iter, seed=123)
    st.session_state.psa_results = psa_res


# ==============================================================================
# PAGE LAYOUT
# ==============================================================================

st.set_page_config(page_title="Diabetes Complications CEA Platform", layout="wide")
init_state()

st.title("Diabetes Complications CEA Platform")
st.caption("Individual-level Markov microsimulation for Type 2 Diabetes complication screening in India -- "
           "the same engine used throughout the thesis, not a simplified stand-in.")

with st.sidebar:
    st.header("Screening Strategy Preset")
    for name, meta in PRESETS.items():
        btn_type = "primary" if st.session_state.active_strategy == name else "secondary"
        if st.button(meta["label"], key=f"preset_{name}", type=btn_type, use_container_width=True):
            apply_preset(name)
            st.rerun()
    st.caption(
        "Frequency-Optimized = ASCVD annual, retinopathy & nephropathy every 8 years, "
        "foot ulcer/neuropathy every 5 years -- the thesis's own coordinate-ascent result. "
        "Any control below can still be adjusted after picking a preset."
    )

    st.divider()
    st.header("Cohort & Horizon")
    st.session_state.n_patients = st.slider("Baseline Cohort Size (N)", 500, 10000, st.session_state.n_patients, step=500)
    st.session_state.time_horizon = st.slider("Time Horizon (Years)", 5, 30, st.session_state.time_horizon)
    st.session_state.wtp_threshold = st.number_input("WTP Threshold (Rs / QALY)", value=float(st.session_state.wtp_threshold), step=10000.0)
    st.session_state.annual_incidence_rate = st.number_input("Annual T2DM Incident Rate", value=float(st.session_state.annual_incidence_rate), step=0.0005, format="%.5f")

    st.divider()
    st.header("Screening Frequency")
    interval_idx = FREQ_OPTIONS.index(st.session_state.screening_interval) if st.session_state.screening_interval in FREQ_OPTIONS else 0
    st.session_state.screening_interval = st.selectbox(
        "Shared Frequency (all screened complications)", FREQ_OPTIONS, index=interval_idx,
        format_func=lambda y: f"Every {y} year(s)", disabled=st.session_state.per_complication_freq,
    )
    st.session_state.per_complication_freq = st.checkbox("Set frequency per complication", value=st.session_state.per_complication_freq)
    if st.session_state.per_complication_freq:
        c1, c2 = st.columns(2)
        with c1:
            st.session_state.interval_retino = st.selectbox("Retinopathy", PER_COMP_FREQ_OPTIONS, index=PER_COMP_FREQ_OPTIONS.index(st.session_state.interval_retino), format_func=lambda y: f"{y} yr", key="sel_retino")
            st.session_state.interval_foot = st.selectbox("Foot Ulcer", PER_COMP_FREQ_OPTIONS, index=PER_COMP_FREQ_OPTIONS.index(st.session_state.interval_foot), format_func=lambda y: f"{y} yr", key="sel_foot")
        with c2:
            st.session_state.interval_nephro = st.selectbox("Nephropathy", PER_COMP_FREQ_OPTIONS, index=PER_COMP_FREQ_OPTIONS.index(st.session_state.interval_nephro), format_func=lambda y: f"{y} yr", key="sel_nephro")
            st.session_state.interval_ascvd = st.selectbox("ASCVD Risk", PER_COMP_FREQ_OPTIONS, index=PER_COMP_FREQ_OPTIONS.index(st.session_state.interval_ascvd), format_func=lambda y: f"{y} yr", key="sel_ascvd")

    st.divider()
    st.header("Complications to Screen")
    c1, c2 = st.columns(2)
    with c1:
        st.session_state.screen_retinopathy = st.checkbox("Retinopathy", value=st.session_state.screen_retinopathy)
        st.session_state.screen_foot = st.checkbox("Foot Ulcer", value=st.session_state.screen_foot)
    with c2:
        st.session_state.screen_nephropathy = st.checkbox("Nephropathy", value=st.session_state.screen_nephropathy)
        st.session_state.screen_ascvd = st.checkbox("ASCVD Risk", value=st.session_state.screen_ascvd)

    with st.expander("Advanced: Test Performance, Cost & Treatment Effect"):
        st.caption("Defaults match the model's own current parameter set (default test modality per complication).")
        st.markdown("**Screening test unit cost (Rs)**")
        c1, c2 = st.columns(2)
        with c1:
            st.session_state.cost_test_retinopathy = st.number_input("Retinopathy (Rs)", value=float(st.session_state.cost_test_retinopathy), step=10.0)
            st.session_state.cost_test_foot = st.number_input("Foot Exam (Rs)", value=float(st.session_state.cost_test_foot), step=10.0)
        with c2:
            st.session_state.cost_test_nephropathy = st.number_input("Nephropathy (Rs)", value=float(st.session_state.cost_test_nephropathy), step=10.0)
            st.session_state.cost_test_ascvd = st.number_input("ASCVD / BP (Rs)", value=float(st.session_state.cost_test_ascvd), step=5.0)

        st.markdown("**Sensitivity / Specificity**")
        c1, c2 = st.columns(2)
        with c1:
            st.session_state.sens_retino = st.slider("Retino Sens", 0.0, 1.0, float(st.session_state.sens_retino))
            st.session_state.sens_nephro = st.slider("Nephro Sens", 0.0, 1.0, float(st.session_state.sens_nephro))
            st.session_state.sens_foot = st.slider("Foot Sens", 0.0, 1.0, float(st.session_state.sens_foot))
            st.session_state.sens_ascvd = st.slider("ASCVD Sens", 0.0, 1.0, float(st.session_state.sens_ascvd))
        with c2:
            st.session_state.spec_retino = st.slider("Retino Spec", 0.0, 1.0, float(st.session_state.spec_retino))
            st.session_state.spec_nephro = st.slider("Nephro Spec", 0.0, 1.0, float(st.session_state.spec_nephro))
            st.session_state.spec_foot = st.slider("Foot Spec", 0.0, 1.0, float(st.session_state.spec_foot))
            st.session_state.spec_ascvd = st.slider("ASCVD Spec", 0.0, 1.0, float(st.session_state.spec_ascvd))

        st.markdown("**Treatment Effect (Hazard Ratio Once Treated)**")
        st.session_state.treatment_hr_micro = st.slider("Microvascular HR (UKPDS 33/80)", 0.0, 1.0, float(st.session_state.treatment_hr_micro))
        st.session_state.treatment_hr_macro = st.slider("Macrovascular HR (UKPDS 80 / ADVANCE)", 0.0, 1.0, float(st.session_state.treatment_hr_macro))

    st.divider()
    run_clicked = st.button("Run CEA Simulation", type="primary", use_container_width=True)
    if run_clicked:
        with st.spinner("Running microsimulation..."):
            run_analysis()

tab_analysis, tab_validation, tab_params, tab_about = st.tabs(
    ["Analysis & Outcomes", "Model Validation", "Model Parameters & Assumptions", "About & Model Guide"]
)

# ------------------------------------------------------------------------------
# TAB: ANALYSIS & OUTCOMES
# ------------------------------------------------------------------------------
with tab_analysis:
    if st.session_state.results is None:
        st.info("Configure a strategy in the sidebar and click **Run CEA Simulation** to see results.")
    else:
        r = st.session_state.results
        ce = r["ce"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Baseline Mean Cost", f"Rs {ce.mean_cost_baseline:,.0f}")
        c2.metric("Intervention Mean Cost", f"Rs {ce.mean_cost_intervention:,.0f}")
        c3.metric("Incremental Cost", f"Rs {ce.incremental_cost:,.0f}")
        c4.metric("Incremental QALYs", f"{ce.incremental_qaly:+.4f}")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("ICER (Rs/QALY)", f"Rs {ce.icer:,.0f}" if np.isfinite(ce.icer) else "Dominant/Dominated")
        c2.metric("Net Monetary Benefit", f"Rs {ce.nmb:,.0f}")
        c3.metric("Net Health Benefit", f"{ce.nhb:+.4f} QALYs")
        c4.metric("Decision", "COST-EFFECTIVE" if ce.is_cost_effective else "NOT COST-EFFECTIVE")

        st.divider()
        st.subheader("Headroom Analysis (Maximum Acceptable Test Cost)")
        df_h = pd.DataFrame(r["headroom"])
        if not df_h.empty:
            df_h_display = df_h.rename(columns={
                "test_name": "Screening Test", "enabled": "Enabled", "base_cost": "Current Cost (Rs)",
                "max_headroom_cost": "Max Headroom Cost (Rs)", "headroom_margin": "Headroom Margin (Rs)",
                "is_cost_effective": "Cost-Effective?",
            })
            st.dataframe(df_h_display, use_container_width=True, hide_index=True)

        st.subheader("Stage-Wise Complication Breakdown")
        st.caption(
            "Screening identifies patients at early/mild disease stages where treatment halts progression, "
            "so early-stage prevalence can rise in the intervention arm while catastrophic end-stage "
            "complications (blindness, ESRD, amputation) drop."
        )
        df_s = pd.DataFrame(r["stage_rows"])
        if not df_s.empty:
            df_s_display = df_s.rename(columns={
                "system": "Organ System", "stage": "Disease Stage", "baseline": "Baseline Count",
                "intervention": "Intervention Count", "diff": "Net Change", "note": "Rationale",
            })
            st.dataframe(df_s_display, use_container_width=True, hide_index=True)

            fig = go.Figure()
            fig.add_trace(go.Bar(name="Baseline", x=df_s["stage"], y=df_s["baseline"], marker_color="#94a3b8"))
            fig.add_trace(go.Bar(name="Intervention", x=df_s["stage"], y=df_s["intervention"], marker_color="#0284c7"))
            fig.update_layout(barmode="group", xaxis_tickangle=-45, height=450,
                               title="Clinical Complication Events: Baseline vs Intervention")
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Indifference Curve (NMB vs NHB across WTP)")
        df_i = pd.DataFrame(r["indifference"])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df_i["wtp"], y=df_i["nmb"], name="NMB (Rs)", line=dict(color="#2563eb", width=2.5)))
        fig.add_hline(y=0, line_dash="dot", line_color="#94a3b8")
        fig.update_layout(height=350, xaxis_title="Willingness to Pay (Rs/QALY)", yaxis_title="Net Monetary Benefit (Rs)")
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("Full text summary report"):
            st.code(r["report_text"], language=None)

        st.divider()
        st.subheader("Probabilistic Sensitivity Analysis")
        psa_cols = st.columns([1, 1, 2])
        n_iter = psa_cols[0].number_input("PSA Iterations", 20, 500, 100, step=20)
        n_pat_iter = psa_cols[1].number_input("Patients per Iteration", 200, 2000, 500, step=100)
        if psa_cols[2].button("Run PSA", key="run_psa_btn"):
            with st.spinner(f"Running {n_iter} PSA iterations..."):
                run_psa(int(n_iter), int(n_pat_iter))

        if st.session_state.psa_results is not None:
            psa_res = st.session_state.psa_results
            cc1, cc2 = st.columns(2)
            with cc1:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=psa_res.incremental_qalys, y=psa_res.incremental_costs, mode="markers",
                                          marker=dict(color="#2563eb", opacity=0.6, size=7), name="PSA Iteration"))
                fig.add_hline(y=0, line_dash="dot", line_color="black")
                fig.add_vline(x=0, line_dash="dot", line_color="black")
                fig.update_layout(height=380, title="Cost-Effectiveness Plane",
                                   xaxis_title="Incremental QALYs", yaxis_title="Incremental Cost (Rs)")
                st.plotly_chart(fig, use_container_width=True)
            with cc2:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=psa_res.wtp_grid, y=[p * 100 for p in psa_res.ceac_probabilities],
                                          mode="lines", line=dict(color="#059669", width=2.5)))
                fig.add_vline(x=st.session_state.wtp_threshold, line_dash="dash", line_color="#e11d48")
                fig.update_layout(height=380, title="Cost-Effectiveness Acceptability Curve",
                                   xaxis_title="WTP (Rs/QALY)", yaxis_title="Probability Cost-Effective (%)", yaxis_range=[0, 100])
                st.plotly_chart(fig, use_container_width=True)
            st.info(f"**{psa_res.n_iterations} iterations** -- probability cost-effective at "
                    f"Rs {st.session_state.wtp_threshold:,.0f}/QALY: "
                    f"**{psa_res.prob_cost_effective_at_target_wtp:.1%}**")

# ------------------------------------------------------------------------------
# TAB: MODEL VALIDATION
# ------------------------------------------------------------------------------
with tab_validation:
    vdata = load_validation_data()
    if vdata is None:
        st.warning("results/full_analysis_results.json not found -- validation evidence unavailable.")
    else:
        st.subheader("Structural Verification (ISPOR-SMDM Checks)")
        st.caption("Seven structural logic checks run against the live model code.")
        df_v = pd.DataFrame(vdata.get("verification_checks", []))
        if not df_v.empty:
            st.dataframe(df_v[["id", "name", "desc", "passed"]].rename(columns={
                "id": "ID", "name": "Check", "desc": "Description", "passed": "Passed"
            }), use_container_width=True, hide_index=True)

        st.subheader("Internal Validation (Source-Parameter Concordance)")
        st.caption(
            "Compares this model's 30-year cumulative incidence against the published no-screening-arm "
            "output of Kaur/Chauhan/Prinja (2021) -- the study its own risk equations are built from. "
            "Checks implementation fidelity, not independent real-world validity."
        )
        istats = vdata.get("internal_stats", {})
        st.markdown(f"**R² = {istats.get('r2', 0):.4f} | Slope = {istats.get('slope', 0):.3f} | MAPE = {istats.get('mape', 0):.1f}%**")
        df_ic = pd.DataFrame(vdata.get("internal_calibration", []))
        if not df_ic.empty:
            st.dataframe(df_ic[["endpoint", "category", "target", "pred", "abs_err"]].rename(columns={
                "endpoint": "Endpoint", "category": "Category", "target": "Target (%)",
                "pred": "Simulated (%)", "abs_err": "Abs. Error (%)"
            }), use_container_width=True, hide_index=True)

        st.subheader("External Validation (CURES-159 / CURES-150 Cohort)")
        st.caption(
            "The Chennai Urban Rural Epidemiology Study is an independent, population-matched Indian "
            "cohort never used to derive any base risk parameter -- this model's only genuinely "
            "independent real-world validity check."
        )
        cstats = vdata.get("cures_stats", {})
        st.markdown(f"**R² = {cstats.get('r2', 0):.4f} | Slope = {cstats.get('slope', 0):.3f} | MAPE = {cstats.get('mape', 0):.1f}%**")
        df_ct = pd.DataFrame(vdata.get("cures_table", []))
        if not df_ct.empty:
            st.dataframe(df_ct[["endpoint", "obs_pct", "pred_pct"]].rename(columns={
                "endpoint": "Endpoint", "obs_pct": "Observed CURES (%)", "pred_pct": "Simulated (%)"
            }), use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------
# TAB: MODEL PARAMETERS & ASSUMPTIONS
# ------------------------------------------------------------------------------
with tab_params:
    st.subheader("Structural Assumptions")
    st.caption("The modelling choices that shape every simulation run, independent of any parameter value below.")
    for title, desc in STRUCTURAL_ASSUMPTIONS:
        st.markdown(f"**{title}.** {desc}")

    st.divider()
    st.subheader("Full Parameter Reference")
    st.caption(
        "Base-case values as loaded from `data/lancet parameters.csv`, before any sidebar override. "
        "This is a reference view, not editable here -- use the sidebar controls to change the "
        "parameters that actually drive a simulation run."
    )
    base_params_dict = load_base_params().to_dict()
    for cat_name, items in PARAM_CATEGORIES:
        with st.expander(cat_name, expanded=False):
            rows = [
                dict(Parameter=label, Key=key, Value=base_params_dict.get(key), Unit=unit)
                for key, label, unit in items
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# ------------------------------------------------------------------------------
# TAB: ABOUT & MODEL GUIDE
# ------------------------------------------------------------------------------
with tab_about:
    st.markdown("""
## Model Architecture

This is a hybrid individual-level Markov microsimulation with a decision-tree screening module
nested inside each annual cycle, built for Primary Health Centre-level screening in India. Each
patient is represented as an individual state vector (age, sex, diabetes duration, hypertension
status, and discrete Markov states for retinopathy, nephropathy, and foot ulcer/neuropathy, plus
acute-event history for stroke and MI) rather than a cohort-average trace, so it captures
patient-level heterogeneity that a conventional cohort Markov model cannot.

**Model Horizon:** 30 Years | **Cycle Length:** 1 Year | **Discount Rate:** 3.0% (costs & QALYs) |
**WTP Threshold:** Rs 2,12,307/QALY

## Where the Parameter Data Comes From

Baseline complication risk equations and transition probabilities are drawn from Kaur, Chauhan,
Prinja et al. (2021, *Lancet Public Health*), itself synthesising CURES Eye Study I, CURES 45, and
multicentric Indian diabetic-foot literature. Health-state utility (HSUV) and cost parameters are
reconciled against this study's own primary cross-sectional survey (N=109 patients, AIIMS Bhopal):
a multivariable regression isolates each complication's independent disutility/cost contribution,
and a closed-form Bayesian posterior blends that survey estimate with Brar et al. (2023) as an
informative prior -- not literature values alone, and not survey values alone. The
willingness-to-pay threshold (Rs 2,12,307/QALY) is the first empirically estimated WTP/QALY for
India (Chugh et al. 2025, *Value Health*), rather than the older 1x-GDP-per-capita heuristic.

## Markov State Transitions

Complications are evaluated sequentially each cycle in a randomized permutation order to
eliminate sequence evaluation bias. Screening's clinical benefit is modelled as a hazard ratio on
progression, applied only once a patient's treatment has actually started (screening-detected or
spontaneously diagnosed alike):

- **Diabetic Retinopathy:** Normal → NPDR → PDR / Macular Edema → Blindness
- **Diabetic Nephropathy:** Normal → Microalbuminuria → Macroalbuminuria → ESRD Dialysis / Transplant
- **Diabetic Foot Ulcer / Neuropathy:** Normal → Simple Ulcer → Infected Ulcer → Minor / Major Amputation
- **ASCVD Risk & Macrovascular Events:** Acute event modeling for Stroke and Myocardial Infarction
  (MI), screened via the WHO/ISH SEAR-D non-laboratory risk tool

## Why Frequency Matters: the Model's Central Finding

A uniform "screen everything annually" bundle is only marginally cost-effective. A
coordinate-ascent search re-optimizing each complication's own screening interval -- ASCVD
annually, retinopathy and nephropathy every 8 years, foot ulcer/neuropathy every 5 years -- is
dominant (cost-saving and more effective) instead. Use the **Screening Strategy Preset** buttons
in the sidebar to compare the Annual Bundle against this Frequency-Optimized Bundle directly.

## Economic Outcome Formulas

```
Net Monetary Benefit (NMB) = (WTP x Delta-QALY) - Delta-Cost
Net Health Benefit  (NHB)  = Delta-QALY - (Delta-Cost / WTP)
Headroom Threshold Cost    = Maximum screening-test unit price where NMB >= 0
```

NMB is this model's primary decision metric throughout: its sign alone gives an unambiguous
cost-effectiveness call, whereas the ICER's sign is ambiguous between a dominant and a dominated
strategy. See the **Model Validation** tab for the model's internal and external validation
evidence.

## Key Citations

- **Baseline risk equations:** Kaur G, Chauhan AS, Prinja S, et al. Cost-effectiveness of
  population-based screening for diabetes and hypertension in India. *Lancet Public Health*. 2021.
- **HSUV/cost reference prior:** Brar SK, et al. Health-related quality of life and cost of
  diabetes complications in India. 2023.
- **External validation cohort:** Anjana RM, et al. CURES-159 (Chennai Urban Rural Epidemiology
  Study), *Indian J Med Res*.
- **Willingness-to-pay threshold:** Chugh Y, Jyani G, Kar SS, et al. Estimating the
  Willingness-to-Pay per Quality-Adjusted Life-Year to Aid Health Technology Assessment in India.
  *Value Health*. 2025.
- **ASCVD screening tool:** Das H, et al. WHO/ISH SEAR-D non-laboratory-based cardiovascular risk
  prediction. 2022.
""")
