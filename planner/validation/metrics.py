"""
metrics.py — Mission Metrics Reporting
========================================
Computes, formats, and exports performance metrics for both aircraft
and spacecraft missions. Generates the constraint audit summary and
final numeric report saved to /outputs/summary.json.

AeroPlanX | Unified Mission Planning Framework
"""

from __future__ import annotations
import csv
import json
import os
from typing import Dict, List, Any

import numpy as np


# ---------------------------------------------------------------------------
# Constraint Audit Report
# ---------------------------------------------------------------------------

class ConstraintAudit:
    """Summarise constraint check results from a Plan's audit trail."""

    def __init__(self, audit_log: List):
        self.log = audit_log

    def count_by_constraint(self) -> Dict[str, Dict[str, int]]:
        """Return {constraint_name: {passed: N, failed: N}} from audit log."""
        counts: Dict[str, Dict[str, int]] = {}
        for (t, cname, passed, reason) in self.log:
            if cname not in counts:
                counts[cname] = {"passed": 0, "failed": 0}
            if passed:
                counts[cname]["passed"] += 1
            else:
                counts[cname]["failed"] += 1
        return counts

    def total_violations(self) -> int:
        return sum(1 for (_, _, passed, _) in self.log if not passed)

    def print_table(self) -> None:
        counts = self.count_by_constraint()
        print(f"\n  {'Constraint':<26} {'Checked':>8} {'Passed':>8} {'Failed':>8}")
        print(f"  {'-'*55}")
        for name, c in sorted(counts.items()):
            total = c["passed"] + c["failed"]
            fail_str = str(c["failed"]) if c["failed"] == 0 else f"  *** {c['failed']} ***"
            print(f"  {name:<26} {total:>8} {c['passed']:>8} {fail_str:>8}")
        print(f"  {'-'*55}")
        print(f"  {'TOTAL VIOLATIONS':<26} {' ':>8} {' ':>8} {self.total_violations():>8}")


# ---------------------------------------------------------------------------
# Plan Metrics
# ---------------------------------------------------------------------------

class PlanMetrics:
    """Compute standard performance metrics from a completed Plan."""

    def __init__(self, plan: Any, domain: str = "unknown"):
        self.plan = plan
        self.domain = domain

    def to_dict(self) -> Dict:
        """Return metrics as a dictionary."""
        return {
            "domain": self.domain,
            "total_time_sec": round(self.plan.total_time, 2),
            "total_steps": len(self.plan.actions),
            "final_energy": round(self.plan.final_energy, 4),
            "energy_used_pct": round((1.0 - self.plan.final_energy) * 100, 2),
            "objective_score": round(self.plan.objective_score, 4),
            "constraint_violations": self.plan.violation_count,
            "valid": self.plan.is_valid,
            "solver_wall_sec": round(self.plan.elapsed_wall_sec, 3),
        }

    def print_summary(self) -> None:
        m = self.to_dict()
        print(f"\n  Plan Summary [{self.domain.upper()}]")
        for k, v in m.items():
            print(f"    {k:<30}: {v}")


# ---------------------------------------------------------------------------
# Baseline Comparison
# ---------------------------------------------------------------------------

class BaselineComparison:
    """Compare UnifiedPlanner vs greedy baseline performance."""

    def __init__(self, planner_metrics: Dict, greedy_metrics: Dict):
        self.p = planner_metrics
        self.g = greedy_metrics

    def delta_table(self) -> Dict:
        """Return percentage improvements of planner over greedy."""
        deltas = {}
        for key in ["total_time_sec", "final_energy", "objective_score"]:
            p_val = self.p.get(key, 0)
            g_val = self.g.get(key, 0)
            if g_val != 0:
                deltas[f"{key}_delta_pct"] = round((p_val - g_val) / abs(g_val) * 100, 2)
        return deltas

    def print_comparison(self) -> None:
        print(f"\n  {'Metric':<30} {'Planner':>12} {'Greedy':>12} {'Δ%':>8}")
        print(f"  {'-'*65}")
        for key in ["total_time_sec", "final_energy", "objective_score"]:
            p_val = self.p.get(key, "N/A")
            g_val = self.g.get(key, "N/A")
            d = self.delta_table().get(f"{key}_delta_pct", "—")
            print(f"  {key:<30} {str(p_val):>12} {str(g_val):>12} {str(d):>7}%")


# ---------------------------------------------------------------------------
# Summary Export
# ---------------------------------------------------------------------------

def save_summary(
    aircraft_metrics: Dict,
    spacecraft_metrics: Dict,
    mc_results: Dict,
    output_dir: str = "outputs",
) -> None:
    """
    Save the master summary JSON file that is read by run.py
    for final validation and by the frontend dashboard.
    """
    os.makedirs(output_dir, exist_ok=True)

    total_violations = (
        aircraft_metrics.get("constraint_violations", 0)
        + spacecraft_metrics.get("constraint_violations", 0)
        + mc_results.get("total_constraint_violations", 0)
    )

    summary = {
        "aeroplax_version": "1.0.0",
        "total_constraint_violations": total_violations,
        "aircraft": aircraft_metrics,
        "spacecraft": spacecraft_metrics,
        "monte_carlo": {
            "n_runs": mc_results.get("n_runs", 0),
            "success_rate": mc_results.get("success_rate", 0.0),
            "greedy_success_rate": mc_results.get("greedy_success_rate", 0.0),
            "total_violations": mc_results.get("total_constraint_violations", 0),
        },
        "validation_passed": total_violations == 0,
    }

    path = os.path.join(output_dir, "summary.json")
    with open(path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  [Metrics] Summary saved: {path}")
    print(f"  [Metrics] TOTAL CONSTRAINT VIOLATIONS: {total_violations}")
    print(f"  [Metrics] VALIDATION PASSED: {summary['validation_passed']}")

    # Also save individual CSVs for the schedule/trajectory viewers
    _save_aircraft_csv(aircraft_metrics, output_dir)
    _save_spacecraft_csv(spacecraft_metrics, output_dir)


def _save_aircraft_csv(metrics: Dict, output_dir: str) -> None:
    """Export aircraft metrics to CSV."""
    path = os.path.join(output_dir, "aircraft_metrics.csv")
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for k, v in metrics.items():
            if not isinstance(v, dict):
                writer.writerow([k, v])
    print(f"  [Metrics] Aircraft CSV: {path}")


def _save_spacecraft_csv(metrics: Dict, output_dir: str) -> None:
    """Export spacecraft metrics to CSV."""
    path = os.path.join(output_dir, "spacecraft_metrics.csv")
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value"])
        for k, v in metrics.items():
            if not isinstance(v, dict):
                writer.writerow([k, v])
    print(f"  [Metrics] Spacecraft CSV: {path}")
