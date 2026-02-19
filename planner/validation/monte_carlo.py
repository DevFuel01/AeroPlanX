"""
monte_carlo.py — Monte-Carlo Validation for Aircraft Mission
============================================================
Runs the aircraft mission planner N times with different wind seeds
to assess robustness under atmospheric uncertainty.

Methodology
-----------
- N=50 independent runs, each with a different seeded wind model
- For each run: extract success, time, energy, constraint violations
- Compare UnifiedPlanner vs naive greedy baseline
- Output: statistical summary + box plots

Success criterion: all waypoints visited, zero constraint violations.

AeroPlanX | Unified Mission Planning Framework
"""

from __future__ import annotations
import json
import os
import time as wallclock
from typing import Dict, List

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from planner.aircraft.mission import AircraftMission
from planner.core.objective import GreedyBaselineObjective


# ---------------------------------------------------------------------------
# Monte-Carlo Runner
# ---------------------------------------------------------------------------

def run_monte_carlo(
    n_runs: int = 50,
    output_dir: str = "outputs",
    seeds: List[int] = None,
    verbose: bool = False,
) -> Dict:
    """
    Run Monte-Carlo wind robustness tests for the aircraft mission.

    Parameters
    ----------
    n_runs     : number of independent runs
    output_dir : directory to save results and plots
    seeds      : list of integer seeds (if None, uses range(n_runs))
    verbose    : print per-run details

    Returns
    -------
    results : dict with aggregate statistics
    """
    os.makedirs(output_dir, exist_ok=True)
    if seeds is None:
        seeds = list(range(n_runs))

    print(f"\n{'='*60}")
    print(f"  MONTE-CARLO VALIDATION (N={n_runs} runs)")
    print(f"{'='*60}")

    planner_results = []
    greedy_results = []

    for i, seed in enumerate(seeds):
        print(f"  Run {i+1:3d}/{n_runs} | seed={seed:4d}", end="  ")

        # --- UnifiedPlanner run ---
        t0 = wallclock.time()
        mission = AircraftMission(
            wind_seed=seed,
            output_dir=output_dir,
            verbose=False,  # Suppress per-step output
        )
        plan, metrics = mission.run(save_plots=(i == 0))  # Save plot only for first run
        elapsed = wallclock.time() - t0

        planner_results.append({
            "seed": seed,
            "success": plan.is_valid and metrics["waypoints_missed"] == 0,
            "total_time_sec": plan.total_time,
            "final_energy": plan.final_energy,
            "waypoints_visited": metrics["waypoints_visited"],
            "waypoints_total": metrics["waypoints_total"],
            "constraint_violations": plan.violation_count,
            "wall_sec": elapsed,
        })

        # --- Greedy baseline run ---
        t0 = wallclock.time()
        mission_g = AircraftMission(
            wind_seed=seed,
            output_dir=output_dir,
            verbose=False,
        )
        # Override objective with greedy baseline
        from planner.core.planner import UnifiedPlanner
        from planner.core.objective import GreedyBaselineObjective

        init_state = mission_g._build_initial_state()
        # Advance wp0 — aircraft starts at WP0 so check & advance immediately
        init_state = mission_g._waypoint_advance_post_action(init_state, None)
        constraints_g = mission_g._build_constraints()
        objective_g = GreedyBaselineObjective()

        planner_g = UnifiedPlanner(verbose=False)
        plan_g = planner_g.solve(
            initial_state=init_state,
            candidate_generator=mission_g._candidate_generator,
            constraints=constraints_g,
            objective=objective_g,
            terminal_condition=mission_g._terminal_condition,
            post_action_hook=mission_g._waypoint_advance_post_action,
            config={"max_steps": 500, "max_wall_sec": 15.0},
        )
        elapsed_g = wallclock.time() - t0
        wps_g = plan_g.states[-1].payload.get("waypoint_index", 0) if plan_g.states else 0


        greedy_results.append({
            "seed": seed,
            "success": plan_g.is_valid and wps_g >= len(mission_g.waypoints),
            "total_time_sec": plan_g.total_time,
            "final_energy": plan_g.final_energy,
            "waypoints_visited": wps_g,
            "constraint_violations": plan_g.violation_count,
            "wall_sec": elapsed_g,
        })

        status = "✓" if planner_results[-1]["success"] else "✗"
        print(f"[{status}] t={plan.total_time/60:.1f}min  E={plan.final_energy:.3f}  "
              f"WPs={metrics['waypoints_visited']}/{metrics['waypoints_total']}  "
              f"viol={plan.violation_count}")

    # Aggregate statistics
    results = _aggregate_stats(planner_results, greedy_results, n_runs)
    _print_summary(results)
    _save_plots(planner_results, greedy_results, output_dir)

    # Save to JSON
    out_path = os.path.join(output_dir, "monte_carlo_results.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  [MC] Results saved: {out_path}")

    return results


# ---------------------------------------------------------------------------
# Spacecraft Monte-Carlo Runner
# ---------------------------------------------------------------------------

def run_spacecraft_mc(
    n_runs: int = 20,
    output_dir: str = "outputs",
    verbose: bool = False,
) -> Dict:
    """
    Run Monte-Carlo robustness tests for the spacecraft mission.

    Varies:
      - Power generation efficiency (80% - 100% nominal)
      - Pointing error (0 - 5 degrees), reducing effective window duration

    Returns
    -------
    results : dict with aggregate statistics
    """
    from planner.spacecraft.mission import SpacecraftMission

    print(f"\n{'-'*60}")
    print(f"  SPACECRAFT ROBUSTNESS VALIDATION (N={n_runs} runs)")
    print(f"{'-'*60}")

    runs = []
    
    # Use a fixed seed for reproducibility of the set of runs
    rng = np.random.default_rng(seed=42)

    for i in range(n_runs):
        # Sample robustness parameters
        power_cmd = rng.uniform(0.80, 1.00)  # 80-100% power
        point_err = rng.uniform(0.0, 5.0)    # 0-5 deg error

        print(f"  Run {i+1:3d}/{n_runs} | Pwr={power_cmd:.0%} Err={point_err:.1f}°", end="  ")

        t0 = wallclock.time()
        mission = SpacecraftMission(
            output_dir=output_dir,
            verbose=False,
            power_degradation=power_cmd,
            pointing_error=point_err,
        )
        plan, metrics = mission.run(save_plots=False)
        elapsed = wallclock.time() - t0

        runs.append({
            "run_id": i,
            "power_factor": power_cmd,
            "pointing_error": point_err,
            "success": plan.is_valid and plan.violation_count == 0,
            "constraint_violations": plan.violation_count,
            "science_delivered": metrics["science_delivered"],
            "delivery_efficiency": metrics["delivery_efficiency_pct"],
            "orbits": metrics["orbits_completed"],
            "wall_sec": elapsed,
        })
        
        status = "✓" if runs[-1]["success"] else "✗"
        print(f"[{status}] Sci={metrics['science_delivered']:.0f} "
              f"Eff={metrics['delivery_efficiency_pct']:.1f}% "
              f"Viol={plan.violation_count}")

    # Aggregate stats
    success_count = sum(1 for r in runs if r["success"])
    total_violations = sum(r["constraint_violations"] for r in runs)
    
    sci_vals = [r["science_delivered"] for r in runs]
    eff_vals = [r["delivery_efficiency"] for r in runs]

    stats = {
        "n_runs": n_runs,
        "success_rate": success_count / n_runs,
        "total_constraint_violations": total_violations,
        "science_delivered": {
            "mean": float(np.mean(sci_vals)),
            "min": float(np.min(sci_vals)),
            "std": float(np.std(sci_vals)),
        },
        "delivery_efficiency": {
            "mean": float(np.mean(eff_vals)),
            "min": float(np.min(eff_vals)),
        },
        "raw_runs": runs
    }
    
    # Save results
    out_path = os.path.join(output_dir, "spacecraft_mc_results.json")
    with open(out_path, "w") as f:
        json.dump(stats, f, indent=2)
        
    print(f"\n  [SC-MC] Results saved: {out_path}")
    print(f"  [SC-MC] Success Rate: {stats['success_rate']*100:.1f}%")
    print(f"  [SC-MC] Mean Science: {stats['science_delivered']['mean']:.1f} (std={stats['science_delivered']['std']:.1f})")
    
    return stats


def _aggregate_stats(planner_results, greedy_results, n_runs) -> Dict:
    """Compute aggregate statistics from MC runs."""
    def stats(key, data):
        vals = [r[key] for r in data]
        return {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }

    p_success = sum(1 for r in planner_results if r["success"])
    g_success = sum(1 for r in greedy_results if r["success"])

    return {
        "n_runs": n_runs,
        "success_rate": p_success / n_runs,
        "greedy_success_rate": g_success / n_runs,
        "total_constraint_violations": sum(r["constraint_violations"] for r in planner_results),
        "planner": {
            "time_sec": stats("total_time_sec", planner_results),
            "final_energy": stats("final_energy", planner_results),
            "waypoints_visited": stats("waypoints_visited", planner_results),
            "wall_sec": stats("wall_sec", planner_results),
        },
        "greedy": {
            "time_sec": stats("total_time_sec", greedy_results),
            "final_energy": stats("final_energy", greedy_results),
            "waypoints_visited": stats("waypoints_visited", greedy_results),
            "wall_sec": stats("wall_sec", greedy_results),
        },
        "raw_planner": planner_results,
        "raw_greedy": greedy_results,
    }


def _print_summary(results: Dict) -> None:
    """Print formatted summary to console."""
    print(f"\n{'='*60}")
    print("  MONTE-CARLO RESULTS SUMMARY")
    print(f"{'='*60}")
    print(f"  N runs            : {results['n_runs']}")
    print(f"  Planner success   : {results['success_rate']*100:.1f}%")
    print(f"  Greedy success    : {results['greedy_success_rate']*100:.1f}%")
    print(f"  Total violations  : {results['total_constraint_violations']}")
    p = results["planner"]
    g = results["greedy"]
    print(f"\n  {'Metric':<25} {'Planner':>12} {'Greedy':>12}")
    print(f"  {'-'*50}")
    print(f"  {'Mission Time [min]':<25} "
          f"{p['time_sec']['mean']/60:>10.1f}   "
          f"{g['time_sec']['mean']/60:>10.1f}")
    print(f"  {'Final Energy':<25} "
          f"{p['final_energy']['mean']:>12.3f}   "
          f"{g['final_energy']['mean']:>10.3f}")
    print(f"  {'WPs Visited (mean)':<25} "
          f"{p['waypoints_visited']['mean']:>12.1f}   "
          f"{g['waypoints_visited']['mean']:>10.1f}")


def _save_plots(planner_results, greedy_results, output_dir) -> None:
    """Save Monte-Carlo result plots."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.patch.set_facecolor("#0d1117")

    plots = [
        ("total_time_sec", "Mission Time [sec]", 60.0),
        ("final_energy", "Final Energy [%]", 100.0),
        ("waypoints_visited", "Waypoints Visited", 1.0),
    ]

    for ax, (key, ylabel, scale) in zip(axes, plots):
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#444")

        p_vals = [r[key] * scale for r in planner_results]
        g_vals = [r[key] * scale for r in greedy_results]

        bp = ax.boxplot(
            [p_vals, g_vals],
            labels=["UnifiedPlanner", "Greedy"],
            patch_artist=True,
            medianprops=dict(color="white", linewidth=2),
            whiskerprops=dict(color="#888"),
            capprops=dict(color="#888"),
            flierprops=dict(marker="o", color="#ff4444", markersize=4),
        )
        colors = ["#4a9eff", "#ff9900"]
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax.set_title(ylabel, color="white", fontsize=10)
        ax.grid(axis="y", color="#222", alpha=0.5)

    fig.suptitle(f"Monte-Carlo Validation Results (N={len(planner_results)} runs)",
                 color="white", fontsize=13, y=1.02)

    path = os.path.join(output_dir, "monte_carlo_comparison.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  [Plot] Saved: {path}")

    # Success rate bar chart
    fig2, ax = plt.subplots(figsize=(6, 4))
    fig2.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#161b22")
    ax.tick_params(colors="white")

    p_sr = sum(1 for r in planner_results if r["success"]) / len(planner_results) * 100
    g_sr = sum(1 for r in greedy_results if r["success"]) / len(greedy_results) * 100

    bars = ax.bar(["UnifiedPlanner", "Greedy Baseline"], [p_sr, g_sr],
                  color=["#4a9eff", "#ff9900"], alpha=0.8)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Success Rate [%]", color="white")
    ax.set_title("Mission Success Rate (Zero Violations)", color="white")
    ax.axhline(100, color="#00ff88", linewidth=1, linestyle="--", alpha=0.5)
    for bar, val in zip(bars, [p_sr, g_sr]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1,
                f"{val:.0f}%", ha="center", color="white", fontweight="bold")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")

    path2 = os.path.join(output_dir, "monte_carlo_success_rate.png")
    plt.tight_layout()
    plt.savefig(path2, dpi=150, bbox_inches="tight", facecolor=fig2.get_facecolor())
    plt.close()
    print(f"  [Plot] Saved: {path2}")
