# Diabetes Complications CEA Platform

A self-contained Streamlit app for the cost-effectiveness analysis engine behind the thesis
*"Developing a Diabetes Complication Screening Package through Health Economic Modelling"* --
an individual-level Markov microsimulation for Type 2 Diabetes complication screening at
Primary Health Centres in India.

This is not a simplified demo model: it imports the actual `diabetes_engine` package used to
produce every result in the thesis -- the same risk equations (Kaur/Chauhan/Prinja 2021),
the same primary-survey-reconciled HSUV/cost parameters (Bayesian posterior blending a
109-patient survey with Brar et al. 2023), the same CURES-159/CURES-150 external validation,
and the same India-specific willingness-to-pay threshold (Chugh et al. 2025).

## Features

- **Screening Strategy Presets** -- one click to compare Standard Care, the uniform Annual
  Bundle, or the thesis's own Frequency-Optimized Bundle (ASCVD annual; retinopathy and
  nephropathy every 8 years; foot ulcer/neuropathy every 5 years).
- **Per-complication screening frequency** -- set each complication's own interval instead of
  one shared cadence.
- **Full cost-effectiveness output** -- incremental cost/QALY, ICER, Net Monetary Benefit, Net
  Health Benefit, headroom (maximum acceptable test price) analysis, and a stage-wise
  complication breakdown.
- **Probabilistic Sensitivity Analysis** -- on-demand Monte Carlo PSA with a cost-effectiveness
  plane and acceptability curve (CEAC).
- **Model Validation tab** -- the model's actual ISPOR-SMDM structural checks, internal
  concordance, and CURES external validation results.
- **Model Parameters & Assumptions tab** -- every parameter's base-case value, organized by
  category, plus the model's core structural assumptions.

## Running locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploying on Streamlit Community Cloud

Point Streamlit Cloud at this repository's `app.py` -- no separate backend is needed, everything
runs in-process.

## Repository layout

```
app.py                  Streamlit application (UI + engine wiring)
diabetes_engine/        The thesis's simulation engine (parameters, Markov models, screening
                         decision tree, microsimulation, PSA)
data/lancet parameters.csv   Base-case parameter values
results/full_analysis_results.json   Precomputed validation evidence (verification checks,
                         internal calibration, CURES external validation)
```

## Key citations

- Kaur G, Chauhan AS, Prinja S, et al. Cost-effectiveness of population-based screening for
  diabetes and hypertension in India. *Lancet Public Health*. 2021.
- Brar SK, et al. Health-related quality of life and cost of diabetes complications in India. 2023.
- Anjana RM, et al. CURES-159 (Chennai Urban Rural Epidemiology Study), *Indian J Med Res*.
- Chugh Y, Jyani G, Kar SS, et al. Estimating the Willingness-to-Pay per Quality-Adjusted
  Life-Year to Aid Health Technology Assessment in India. *Value Health*. 2025.
- Das H, et al. WHO/ISH SEAR-D non-laboratory-based cardiovascular risk prediction. 2022.
