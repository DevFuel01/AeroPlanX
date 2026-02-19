"""
weight_tuner.py — AI-Assisted Objective Weight Tuner
=====================================================
Heuristic module that analyses a completed Plan and suggests or applies
adjusted objective weights to improve mission performance under uncertainty.

Design Principles (AI Safety Guardrails)
-----------------------------------------
1. NEVER bypasses constraints — weight adjustments only influence the
   objective score; hard constraints always remain fully deterministic.
2. NEVER makes feasibility decisions — infeasible actions are still
   rejected by ConstraintChecker regardless of any weight value.
3. All suggested weights are bounded — clamped to [min, max] ranges
   to prevent runaway values that destabilise the planner.
4. Fully documented — every suggestion includes a human-readable
   rationale explaining why the adjustment was made.
5. Opt-in — the tuner only modifies weights when explicitly called.
   Default behaviour: suggest only, do not apply.

Algorithm (Heuristic, Not ML)
------------------------------
For each weight in the objective function:
  1. Compute a "pressure signal" from the completed plan:
     - idle_fraction: proportion of steps that were idle actions
     - obs_fraction:  proportion of steps that were observe actions
     - dl_fraction:   proportion of steps that were downlink actions
     - missed_margin: proportion of open windows the planner did not use
  2. Compare measured fractions against target fractions (configurable).
  3. If a fraction is below target → increase its associated weight.
  4. If a fraction is above target → decrease its associated weight.
  5. Apply a conservative learning rate (default 0.15) to avoid instability.
  6. Clamp each weight to its allowed range.
  7. Log a rationale string for each changed weight.

For aircraft missions:
  - Tuner adjusts w_time, w_energy, w_progress, w_soft.
  - Pressure signal: waypoint completion rate, energy use, mission time.

For spacecraft missions:
  - Tuner adjusts w_observe, w_downlink, w_idle, w_miss_obs, w_miss_dl.
  - Pressure signal: obs_fraction, dl_fraction, idle_fraction, window usage.

AeroPlanX | Unified Mission Planning Framework
"""

from __future__ import annotations
import math
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Weight bounds (safety clamps)
# ---------------------------------------------------------------------------

SPACECRAFT_BOUNDS: Dict[str, Tuple[float, float]] = {
    "w_observe":  (0.2, 5.0),
    "w_downlink": (0.5, 8.0),
    "w_idle":     (0.0001, 0.05),
    "w_soft":     (0.1, 3.0),
    "w_miss_obs": (5.0, 100.0),
    "w_miss_dl":  (5.0, 80.0),
}

AIRCRAFT_BOUNDS: Dict[str, Tuple[float, float]] = {
    "w_time":     (0.1, 5.0),
    "w_energy":   (0.1, 5.0),
    "w_progress": (0.5, 10.0),
    "w_soft":     (0.1, 5.0),
}


# ---------------------------------------------------------------------------
# WeightTuner
# ---------------------------------------------------------------------------

class WeightTuner:
    """
    AI-assisted heuristic objective weight tuner.

    Analyses a completed Plan and suggests adjusted weights for the
    objective function to improve performance in future runs.

    Parameters
    ----------
    learning_rate : float
        Fractional step size for weight updates. Default 0.15 (15%).
        Conservative to avoid oscillation.
    verbose : bool
        Print tuning report to stdout. Default True.
    """

    def __init__(
        self,
        learning_rate: float = 0.15,
        verbose: bool = True,
    ):
        self.lr = learning_rate
        self.verbose = verbose

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    def analyse_spacecraft(
        self,
        plan: Any,
        objective: Any,
        target_windows: Dict,
        station_windows: Dict,
        apply: bool = False,
    ) -> Dict[str, Any]:
        """
        Analyse a spacecraft Plan and suggest weight adjustments.

        Parameters
        ----------
        plan            : completed Plan object
        objective       : MaxScienceValueObjective instance
        target_windows  : dict name → list[VisibilityWindow]
        station_windows : dict name → list[VisibilityWindow]
        apply           : if True, update objective weights in-place

        Returns
        -------
        dict with keys:
          original_weights  : weights before tuning
          suggested_weights : heuristically tuned weights
          rationale         : list of human-readable explanation strings
          applied           : bool — whether weights were applied
        """
        from planner.core.action import ObserveAction, DownlinkAction, IdleAction

        # ── Compute action distribution ──────────────────────────────────
        n = len(plan.actions)
        if n == 0:
            return {"error": "Empty plan — nothing to analyse"}

        n_obs = sum(1 for a in plan.actions if isinstance(a, ObserveAction))
        n_dl  = sum(1 for a in plan.actions if isinstance(a, DownlinkAction))
        n_idle = n - n_obs - n_dl

        obs_frac  = n_obs  / n
        dl_frac   = n_dl   / n
        idle_frac = n_idle / n

        # ── Window utilisation ───────────────────────────────────────────
        total_obs_windows = sum(len(v) for v in target_windows.values())
        total_dl_windows  = sum(len(v) for v in station_windows.values())
        window_util  = n_obs / max(total_obs_windows, 1)
        contact_util = n_dl  / max(total_dl_windows, 1)

        # ── Science delivery efficiency ──────────────────────────────────
        final = plan.states[-1] if plan.states else None
        sci_collected = final.payload.get("science_collected", 0.0) if final else 0.0
        sci_delivered = final.payload.get("science_delivered", 0.0) if final else 0.0
        delivery_eff  = sci_delivered / max(sci_collected, 1.0)

        # ── Read current weights ─────────────────────────────────────────
        orig = {
            "w_observe":  objective.w_observe,
            "w_downlink": objective.w_downlink,
            "w_idle":     objective.w_idle,
            "w_soft":     objective.w_soft,
            "w_miss_obs": objective.w_miss_obs,
            "w_miss_dl":  objective.w_miss_dl,
        }
        suggested = dict(orig)
        rationale: List[str] = []

        # ── Heuristic adjustment rules ───────────────────────────────────

        # Rule 1: Too many idle steps → planner is not prioritising observation
        if idle_frac > 0.90:
            delta = self.lr * orig["w_observe"]
            suggested["w_observe"] += delta
            suggested["w_miss_obs"] *= (1.0 + self.lr)
            rationale.append(
                f"idle_frac={idle_frac:.1%} > 90% → w_observe +{delta:.3f}, "
                f"w_miss_obs ×{1+self.lr:.2f} (planner under-observing)"
            )

        # Rule 2: Low window utilisation → increase observation incentive
        if window_util < 0.70:
            delta = self.lr * 0.5 * orig["w_observe"]
            suggested["w_observe"] += delta
            rationale.append(
                f"window_util={window_util:.1%} < 70% → w_observe +{delta:.3f} "
                f"(many obs windows were missed)"
            )

        # Rule 3: Low delivery efficiency → increase downlink weight
        if delivery_eff < 0.85:
            delta = self.lr * orig["w_downlink"]
            suggested["w_downlink"] += delta
            suggested["w_miss_dl"] *= (1.0 + self.lr * 0.5)
            rationale.append(
                f"delivery_eff={delivery_eff:.1%} < 85% → w_downlink +{delta:.3f}, "
                f"w_miss_dl ×{1+self.lr*0.5:.2f} (science not being downlinked)"
            )

        # Rule 4: Very high delivery efficiency → downlink weight is over-tuned
        if delivery_eff > 0.99 and dl_frac > 0.20:
            delta = self.lr * 0.3 * orig["w_downlink"]
            suggested["w_downlink"] -= delta
            rationale.append(
                f"delivery_eff={delivery_eff:.1%} ≥ 99% with dl_frac={dl_frac:.1%} "
                f"→ w_downlink -{delta:.3f} (downlink over-prioritised, collect more)"
            )

        # Rule 5: Contact window utilisation low → increase dl miss penalty
        if contact_util < 0.50:
            suggested["w_miss_dl"] *= (1.0 + self.lr)
            rationale.append(
                f"contact_util={contact_util:.1%} < 50% → w_miss_dl ×{1+self.lr:.2f} "
                f"(downlink contacts are being wasted)"
            )

        # Rule 6: No violations but soft penalty is high → relax soft weight
        if plan.violation_count == 0 and orig["w_soft"] > 1.0:
            suggested["w_soft"] *= (1.0 - self.lr * 0.3)
            rationale.append(
                f"violation_count=0, w_soft={orig['w_soft']:.2f} → "
                f"w_soft ×{1-self.lr*0.3:.2f} (constraints well-satisfied, relax margin)"
            )

        if not rationale:
            rationale.append(
                "No adjustments needed — plan metrics are within target ranges."
            )

        # ── Clamp to safe bounds ─────────────────────────────────────────
        for key, (lo, hi) in SPACECRAFT_BOUNDS.items():
            if key in suggested:
                clamped = max(lo, min(hi, suggested[key]))
                if abs(clamped - suggested[key]) > 1e-9:
                    rationale.append(
                        f"{key}={suggested[key]:.4f} clamped to [{lo}, {hi}] → {clamped:.4f}"
                    )
                suggested[key] = round(clamped, 5)

        # ── Apply if requested ───────────────────────────────────────────
        applied = False
        if apply:
            for key, val in suggested.items():
                if hasattr(objective, key):
                    setattr(objective, key, val)
            applied = True

        result = {
            "original_weights":  orig,
            "suggested_weights": suggested,
            "rationale":         rationale,
            "applied":           applied,
            "metrics": {
                "obs_fraction":      round(obs_frac,      4),
                "dl_fraction":       round(dl_frac,       4),
                "idle_fraction":     round(idle_frac,     4),
                "window_util":       round(window_util,   4),
                "contact_util":      round(contact_util,  4),
                "delivery_eff_pct":  round(delivery_eff * 100, 2),
            },
        }

        if self.verbose:
            self._print_report("Spacecraft", result)

        return result

    def analyse_aircraft(
        self,
        plan: Any,
        objective: Any,
        waypoints: List,
        apply: bool = False,
    ) -> Dict[str, Any]:
        """
        Analyse an aircraft Plan and suggest weight adjustments.

        Parameters
        ----------
        plan       : completed Plan object
        objective  : MinTimeEnergyObjective instance
        waypoints  : list of (x, y, alt) waypoints
        apply      : if True, update objective weights in-place

        Returns
        -------
        dict with keys: original_weights, suggested_weights, rationale, applied
        """
        n = len(plan.actions)
        if n == 0:
            return {"error": "Empty plan — nothing to analyse"}

        final_state = plan.states[-1] if plan.states else None
        wp_idx      = final_state.payload.get("waypoint_index", 0) if final_state else 0
        total_wps   = len(waypoints)
        wp_completion = wp_idx / max(total_wps, 1)

        final_energy  = plan.final_energy
        mission_time  = plan.total_time
        energy_used   = 1.0 - final_energy  # fraction consumed

        orig = {
            "w_time":     objective.w_time,
            "w_energy":   objective.w_energy,
            "w_progress": objective.w_progress,
            "w_soft":     objective.w_soft,
        }
        suggested = dict(orig)
        rationale: List[str] = []

        # Rule 1: Not all waypoints reached → increase progress reward
        if wp_completion < 1.0:
            delta = self.lr * orig["w_progress"]
            suggested["w_progress"] += delta
            rationale.append(
                f"wp_completion={wp_completion:.1%} < 100% → "
                f"w_progress +{delta:.3f} (not all waypoints visited)"
            )

        # Rule 2: High energy consumption → increase energy weight
        if energy_used > 0.50:
            delta = self.lr * orig["w_energy"]
            suggested["w_energy"] += delta
            rationale.append(
                f"energy_used={energy_used:.1%} > 50% → "
                f"w_energy +{delta:.3f} (penalise high energy cost more)"
            )

        # Rule 3: Energy well conserved → can reduce energy weight
        if energy_used < 0.15 and wp_completion >= 1.0:
            delta = self.lr * 0.5 * orig["w_energy"]
            suggested["w_energy"] -= delta
            suggested["w_progress"] += delta * 0.5
            rationale.append(
                f"energy_used={energy_used:.1%} < 15%, all WPs done → "
                f"w_energy -{delta:.3f}, w_progress +{delta*0.5:.3f} "
                f"(shift emphasis from efficiency to speed)"
            )

        # Rule 4: Zero violations → relax soft weight slightly
        if plan.violation_count == 0 and orig["w_soft"] > 0.5:
            suggested["w_soft"] *= (1.0 - self.lr * 0.3)
            rationale.append(
                f"violation_count=0 → w_soft ×{1-self.lr*0.3:.2f} "
                f"(constraints well-satisfied)"
            )

        if not rationale:
            rationale.append(
                "No adjustments needed — plan metrics are within target ranges."
            )

        # Clamp
        for key, (lo, hi) in AIRCRAFT_BOUNDS.items():
            if key in suggested:
                clamped = max(lo, min(hi, suggested[key]))
                suggested[key] = round(clamped, 5)

        applied = False
        if apply:
            for key, val in suggested.items():
                if hasattr(objective, key):
                    setattr(objective, key, val)
            applied = True

        result = {
            "original_weights":  orig,
            "suggested_weights": suggested,
            "rationale":         rationale,
            "applied":           applied,
            "metrics": {
                "waypoint_completion_pct": round(wp_completion * 100, 2),
                "energy_used_pct":         round(energy_used * 100, 2),
                "mission_time_min":        round(mission_time / 60, 2),
                "violations":              plan.violation_count,
            },
        }

        if self.verbose:
            self._print_report("Aircraft", result)

        return result

    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------

    def _print_report(self, domain: str, result: Dict) -> None:
        """Print a formatted tuning report to stdout."""
        print(f"\n{'='*58}")
        print(f"  [WeightTuner] {domain} — Heuristic Weight Analysis")
        print(f"{'='*58}")

        metrics = result.get("metrics", {})
        if metrics:
            print("  Metrics:")
            for k, v in metrics.items():
                print(f"    {k:<30s}: {v}")

        orig = result["original_weights"]
        sugg = result["suggested_weights"]
        print("\n  Weight Suggestions:")
        print(f"  {'Parameter':<16} {'Current':>10} {'Suggested':>10} {'Δ':>10}")
        print(f"  {'-'*48}")
        for key in orig:
            o, s = orig[key], sugg[key]
            delta = s - o
            marker = " ←" if abs(delta) > 1e-9 else ""
            print(f"  {key:<16} {o:>10.4f} {s:>10.4f} {delta:>+10.4f}{marker}")

        print("\n  Rationale:")
        for r in result["rationale"]:
            print(f"    • {r}")
        print(f"{'='*58}\n")
