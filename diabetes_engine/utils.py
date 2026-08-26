import csv
import json
from typing import Dict, Any, List
from .simulation import SimulationResults, CostEffectivenessResult
from .psa import PSAResult

def format_currency_inr(val: float) -> str:
    """Formats a number as Indian Rupees (INR) with commas."""
    if val < 0:
        return f"-Rs.{abs(val):,.2f}"
    return f"Rs.{val:,.2f}"

def generate_summary_report(ce_result: CostEffectivenessResult,
                            res_base: SimulationResults,
                            res_inter: SimulationResults,
                            psa_result: PSAResult = None) -> str:
    """
    Generates a structured text summary report of the economic evaluation.
    """
    lines = []
    lines.append("================================================================================")
    lines.append(" ECONOMIC EVALUATION OF SCREENING FOR DIABETES COMPLICATIONS IN INDIA ")
    lines.append("================================================================================")
    lines.append(f"Baseline Strategy:     {ce_result.baseline_strategy}")
    lines.append(f"Intervention Strategy: {ce_result.intervention_strategy}")
    lines.append(f"WTP Threshold:         {format_currency_inr(ce_result.wtp_threshold)} / QALY")
    lines.append("--------------------------------------------------------------------------------")
    lines.append("1. COST & BENEFIT SUMMARY (30-Year Discounted @ 3%):")
    lines.append(f"  - Baseline Mean Cost:         {format_currency_inr(ce_result.mean_cost_baseline)}")
    lines.append(f"  - Intervention Mean Cost:     {format_currency_inr(ce_result.mean_cost_intervention)}")
    lines.append(f"  - Incremental Cost (Delta C):      {format_currency_inr(ce_result.incremental_cost)}")
    lines.append(f"  - Baseline Mean QALYs:        {ce_result.mean_qaly_baseline:.4f}")
    lines.append(f"  - Intervention Mean QALYs:    {ce_result.mean_qaly_intervention:.4f}")
    lines.append(f"  - Incremental QALYs (Delta QALY): {ce_result.incremental_qaly:.4f}")
    lines.append("--------------------------------------------------------------------------------")
    lines.append("2. COST-EFFECTIVENESS METRICS:")
    if ce_result.incremental_qaly > 0:
        lines.append(f"  - Incremental Cost-Effectiveness Ratio (ICER): {format_currency_inr(ce_result.icer)} per QALY gained")
    else:
        lines.append("  - Incremental Cost-Effectiveness Ratio (ICER): Strategy Dominated")
    lines.append(f"  - Net Monetary Benefit (NMB):                  {format_currency_inr(ce_result.nmb)}")
    lines.append(f"  - Decision Outcome:                            {'COST-EFFECTIVE' if ce_result.is_cost_effective else 'NOT COST-EFFECTIVE'}")
    lines.append("--------------------------------------------------------------------------------")
    lines.append("3. COMPLICATION CUMULATIVE INCIDENCE REDUCTIONS (per cohort):")
    key_mapping = [
        ("retinopathy_total", "Retinopathy Total"),
        ("blindness", "Blindness"),
        ("nephropathy_total", "Nephropathy Total"),
        ("esrd", "ESRD"),
        ("foot_ulcer_total", "Foot Ulcer Total"),
        ("amputation", "Amputation"),
        ("mi", "Myocardial Infarction"),
        ("stroke", "Stroke")
    ]
    for key, label in key_mapping:
        b_cnt = res_base.complication_counts[key]
        i_cnt = res_inter.complication_counts[key]
        diff = b_cnt - i_cnt
        pct = (diff / b_cnt * 100.0) if b_cnt > 0 else 0.0
        lines.append(f"  - {label:<22}: Baseline={b_cnt:<5} Intervention={i_cnt:<5} Avoided={diff:<5} ({pct:.1f}% reduction)")


    if psa_result:
        lines.append("--------------------------------------------------------------------------------")
        lines.append("4. PROBABILISTIC SENSITIVITY ANALYSIS (PSA) RESULTS:")
        lines.append(f"  - PSA Iterations:                      {psa_result.n_iterations}")
        lines.append(f"  - Probability Cost-Effective @ WTP:    {psa_result.prob_cost_effective_at_target_wtp * 100.0:.1f}%")
    lines.append("================================================================================")
    return "\n".join(lines)


def export_results_to_csv(filepath: str, ce_result: CostEffectivenessResult, res_base: SimulationResults, res_inter: SimulationResults):
    """Exports simulation summary and annual time series to CSV."""
    with open(filepath, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["Metric", "Baseline", "Intervention", "Difference"])
        writer.writerow(["Mean Cost (INR)", res_base.mean_cost, res_inter.mean_cost, ce_result.incremental_cost])
        writer.writerow(["Mean QALYs", res_base.mean_qaly, res_inter.mean_qaly, ce_result.incremental_qaly])
        writer.writerow(["ICER (INR/QALY)", "", "", ce_result.icer])
        writer.writerow(["NMB (INR)", "", "", ce_result.nmb])
        writer.writerow([])
        writer.writerow(["Year", "Baseline Discounted Cost", "Intervention Discounted Cost", "Baseline Discounted QALY", "Intervention Discounted QALY"])
        for yr in range(len(res_base.discounted_costs_by_year)):
            writer.writerow([
                yr + 1,
                res_base.discounted_costs_by_year[yr],
                res_inter.discounted_costs_by_year[yr],
                res_base.discounted_qalys_by_year[yr],
                res_inter.discounted_qalys_by_year[yr]
            ])
