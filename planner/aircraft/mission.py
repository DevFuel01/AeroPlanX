"""
mission.py — Aircraft Mission Planner
======================================
Orchestrates a waypoint-based aircraft mission using the UnifiedPlanner.

Responsibilities
----------------
1. Define the mission scenario: waypoints, geofence, starting state
2. Construct ManeuverAction candidates from each waypoint
3. Set up the ConstraintChecker with all aircraft constraints
4. Call UnifiedPlanner.solve() — the shared solver loop
5. Post-process the Plan: build trajectory DataFrame, generate plots

This module is the ONLY aircraft-domain entry point to the planner.
All physics are handled by model.py and wind.py — this file just
wires them together.

AeroPlanX | Unified Mission Planning Framework
"""

from __future__ import annotations
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Headless rendering for server environments
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection

from planner.core.state import MissionState
from planner.core.action import ManeuverAction, IdleAction
from planner.core.constraints import (
    ConstraintChecker,
    EnergyFloorConstraint,
    ClimbRateConstraint,
    GeofenceConstraint,
    AltitudeBandConstraint,
    MaxBankAngleConstraint,
    MaxTurnRateConstraint,
    MissionTimeConstraint,
)
from planner.core.objective import MinTimeEnergyObjective
from planner.core.planner import UnifiedPlanner, Plan
from planner.aircraft.model import AircraftModel
from planner.aircraft.wind import WindModel
from planner.aircraft.wind import WindModel
from planner.aircraft.route_optimizer import order_waypoints
from planner.core.weight_tuner import WeightTuner


# ---------------------------------------------------------------------------
# Default Mission Scenario
# ---------------------------------------------------------------------------

# Geofence polygon (ENU metres from origin) — 10 km × 8 km survey area
DEFAULT_GEOFENCE = [
    (-500, -500),
    (10500, -500),
    (10500, 8500),
    (-500, 8500),
]

# Waypoints to visit (ENU metres from origin, altitude in metres AGL)
DEFAULT_WAYPOINTS: List[Tuple[float, float, float]] = [
    (0.0,    0.0,    300.0),   # WP0 — departure
    (2000.0, 1500.0, 300.0),   # WP1
    (4000.0, 3000.0, 300.0),   # WP2 — survey zone Alpha
    (6000.0, 2000.0, 350.0),   # WP3
    (8000.0, 4000.0, 350.0),   # WP4 — survey zone Bravo
    (9000.0, 6000.0, 300.0),   # WP5
    (7000.0, 7500.0, 300.0),   # WP6 — survey zone Charlie
    (3000.0, 7000.0, 300.0),   # WP7
    (1000.0, 5000.0, 250.0),   # WP8
    (0.0,    0.0,    200.0),   # WP9 — return to base
]


# ---------------------------------------------------------------------------
# Aircraft Mission
# ---------------------------------------------------------------------------

class AircraftMission:
    """
    Waypoint-based fixed-wing UAV mission planner.

    Parameters
    ----------
    waypoints       : list of (x, y, alt) waypoints [m ENU]
    geofence        : list of (x, y) polygon vertices [m ENU]
    wind_seed       : RNG seed for the wind model (default 42)
    aircraft_params : kwargs forwarded to AircraftModel
    output_dir      : directory to save plots and results
    verbose         : print planner progress
    """

    def __init__(
        self,
        waypoints: List[Tuple[float, float, float]] = None,
        geofence: List[Tuple[float, float]] = None,
        wind_seed: int = 42,
        aircraft_params: Optional[Dict] = None,
        output_dir: str = "outputs",
        verbose: bool = True,
        auto_order: bool = True,
    ):
        raw_waypoints = waypoints or DEFAULT_WAYPOINTS
        self.geofence = geofence or DEFAULT_GEOFENCE
        self.wind_seed = wind_seed
        self.output_dir = output_dir
        self.verbose = verbose
        os.makedirs(output_dir, exist_ok=True)

        # Initialise sub-models
        params = aircraft_params or {}
        self.aircraft = AircraftModel(**params)
        self.wind = WindModel(seed=wind_seed)

        # Feature 1: Automatic route ordering
        # The first (start/home) and last (return) waypoints are pinned;
        # intermediate waypoints are re-ordered by nearest-neighbour + 2-opt.
        if auto_order and len(raw_waypoints) > 3:
            self.waypoints = order_waypoints(
                raw_waypoints,
                start_index=0,
                end_index=len(raw_waypoints) - 1,
                algorithm="nn+2opt",
            )
        else:
            self.waypoints = list(raw_waypoints)

        if verbose:
            print(f"\n[AircraftMission] Waypoints: {len(self.waypoints)} | "
                  f"Wind seed: {wind_seed} | "
                  f"Max endurance: {self.aircraft.max_endurance_sec/3600:.2f} hr")

    def _build_initial_state(self) -> MissionState:
        """Construct the starting MissionState at WP0."""
        wp0 = self.waypoints[0]
        return MissionState(
            position=wp0,
            energy=1.0,
            time=0.0,
            attitude=(0.0, 0.0, 0.0),  # (heading, bank, pitch)
            payload={
                "waypoint_index": 0,  # Next waypoint to visit
                "waypoints_visited": [],
                "wind_seed": self.wind_seed,
            },
        )

    def _candidate_generator(self, state: MissionState) -> List[ManeuverAction]:
        """
        Generate ManeuverAction candidates from current state.

        Strategy:
          - Primary: fly to the next waypoint (greedy waypoint following)
          - Backup: short idle if next waypoint would violate constraints
            (handled by planner's idle fallback)
        """
        wp_idx = state.payload.get("waypoint_index", 0)
        candidates = []

        # Candidate 1: Fly directly to the next unvisited waypoint
        if wp_idx < len(self.waypoints):
            target = self.waypoints[wp_idx]
            wind_u, wind_v = self.wind.get_wind(
                state.position[0], state.position[1], state.time
            )
            heading = self.aircraft.compute_heading_to(state.position, target)
            duration = self.aircraft.compute_segment_duration(
                state.position, target, wind_u, wind_v
            )
            bank = self.aircraft.compute_bank_angle(
                state.attitude[0], heading, duration
            )
            energy_rate = self.aircraft.energy_rate(power_fraction=1.0)

            action = ManeuverAction(
                target_position=target,
                airspeed=self.aircraft.cruise_speed,
                wind_vector=(wind_u, wind_v),
                power_fraction=1.0,
                max_power_energy_rate=energy_rate,
                label=f"wp{wp_idx}",
                target_heading=heading,
                bank_angle=bank,
            )
            # Cache duration upfront (avoid the lazy-compute issue)
            action._cached_duration = max(duration, 1.0)
            candidates.append(action)

            # Candidate 2: Same waypoint but at reduced power (if energy low)
            if state.energy < 0.3:
                energy_rate_lo = self.aircraft.energy_rate(power_fraction=0.7)
                action_lo = ManeuverAction(
                    target_position=target,
                    airspeed=self.aircraft.cruise_speed * 0.85,
                    wind_vector=(wind_u, wind_v),
                    power_fraction=0.7,
                    max_power_energy_rate=energy_rate_lo,
                    label=f"wp{wp_idx}_lo",
                    target_heading=heading,
                    bank_angle=bank * 0.7,
                )
                action_lo._cached_duration = max(duration * 1.15, 1.0)
                candidates.append(action_lo)

        return candidates

    def _waypoint_advance_post_action(self, state: MissionState, action) -> MissionState:
        """
        Post-action hook: advance waypoint_index if we've reached the target waypoint.
        The planner calls this after each action is applied to the real state.
        """
        wp_idx = state.payload.get("waypoint_index", 0)
        if wp_idx >= len(self.waypoints):
            return state

        target = self.waypoints[wp_idx]
        dist = math.sqrt(
            (state.position[0] - target[0]) ** 2
            + (state.position[1] - target[1]) ** 2
        )

        if dist < 50.0:  # Within 50 m — waypoint reached
            new_payload = dict(state.payload)
            new_payload["waypoint_index"] = wp_idx + 1
            visited = list(new_payload.get("waypoints_visited", []))
            if wp_idx not in visited:
                visited.append(wp_idx)
            new_payload["waypoints_visited"] = visited
            state = state.clone()
            state.payload = new_payload
        return state

    def _build_constraints(self) -> ConstraintChecker:
        """Assemble the aircraft constraint suite."""
        return ConstraintChecker([
            EnergyFloorConstraint(floor=0.05),
            MissionTimeConstraint(max_time_sec=self.aircraft.max_endurance_sec * 0.95),
            ClimbRateConstraint(max_climb_rate_ms=5.0),
            GeofenceConstraint(self.geofence),
            AltitudeBandConstraint(alt_min_m=50.0, alt_max_m=3000.0),
            MaxBankAngleConstraint(max_bank_deg=self.aircraft.max_bank_deg),
            MaxTurnRateConstraint(max_turn_rate_deg_per_sec=self.aircraft.max_turn_rate_dps),
        ])

    def _terminal_condition(self, state: MissionState) -> bool:
        """Mission complete when all waypoints are visited."""
        wp_idx = state.payload.get("waypoint_index", 0)
        return wp_idx >= len(self.waypoints)

    def run(self, save_plots: bool = True) -> Tuple[Plan, Dict]:
        """
        Execute the aircraft mission using the UnifiedPlanner.

        Returns
        -------
        plan    : completed Plan object
        metrics : dict of performance metrics
        """
        print("\n" + "=" * 60)
        print("  AIRCRAFT MISSION PLANNING")
        print("=" * 60)

        initial_state = self._build_initial_state()
        # Advance wp0 immediately since the aircraft starts there
        initial_state = self._waypoint_advance_post_action(initial_state, None)
        constraints = self._build_constraints()
        objective = MinTimeEnergyObjective(
            w_time=0.4,
            w_energy=0.6,
            w_progress=3.0,
            w_soft=1.0,
            waypoints=self.waypoints,
        )
        objective.attach_constraints(constraints)  # Enable soft penalty scoring

        planner = UnifiedPlanner(verbose=self.verbose)
        plan = planner.solve(
            initial_state=initial_state,
            candidate_generator=self._candidate_generator,
            constraints=constraints,
            objective=objective,
            terminal_condition=self._terminal_condition,
            post_action_hook=self._waypoint_advance_post_action,
            config={
                "max_steps": 500,
                "max_wall_sec": 30.0,
                "idle_step_sec": 30.0,
            },
        )

        # Compute metrics
        metrics = self._compute_metrics(plan)

        if save_plots:
            self._plot_trajectory(plan, metrics)
            self._plot_energy_profile(plan)

        # Feature 3: per-step trajectory export (CSV + JSON)
        self._save_trajectory(plan)

        # AI-Assisted Feature: Heuristic Weight Tuning
        # Analyze the plan and suggest better weights for next time
        tuner = WeightTuner(verbose=self.verbose)
        tuning_result = tuner.analyse_aircraft(
            plan=plan,
            objective=objective,
            waypoints=self.waypoints,
            apply=False  # just suggest for now
        )
        metrics["tuning_suggestions"] = tuning_result

        return plan, metrics

    def _compute_metrics(self, plan: Plan) -> Dict:
        """Extract performance metrics from the completed plan."""
        traj = plan.trajectory()
        wps_visited = 0
        if plan.states:
            wps_visited = plan.states[-1].payload.get("waypoint_index", 0)

        # Constraint violation breakdown
        violation_counts = {}
        for (t, cname, passed, reason) in plan.constraint_audit:
            if not passed:
                violation_counts[cname] = violation_counts.get(cname, 0) + 1

        return {
            "domain": "aircraft",
            "total_time_sec": round(plan.total_time, 2),
            "total_time_min": round(plan.total_time / 60, 2),
            "final_energy": round(plan.final_energy, 4),
            "energy_used_pct": round((1.0 - plan.final_energy) * 100, 2),
            "waypoints_total": len(self.waypoints),
            "waypoints_visited": wps_visited,
            "waypoints_missed": max(0, len(self.waypoints) - wps_visited),
            "constraint_violations": plan.violation_count,
            "violation_breakdown": violation_counts,
            "objective_score": round(plan.objective_score, 2),
            "wind_seed": self.wind_seed,
            "steps": len(plan.actions),
        }

    def _plot_trajectory(self, plan: Plan, metrics: Dict) -> None:
        """Generate and save the aircraft trajectory plot."""
        fig, ax = plt.subplots(1, 1, figsize=(12, 9))
        fig.patch.set_facecolor("#0d1117")
        ax.set_facecolor("#161b22")

        # Draw geofence polygon
        fence_patch = MplPolygon(
            self.geofence, closed=True,
            fill=True, facecolor="#1a2744", edgecolor="#3d6bb5",
            linewidth=2, linestyle="--", alpha=0.5, label="Geofence"
        )
        ax.add_patch(fence_patch)

        # Extract trajectory
        traj = plan.trajectory()
        if traj:
            times = [p[0] for p in traj]
            xs = [p[1] for p in traj]
            ys = [p[2] for p in traj]

            # Colour-code by time
            sc = ax.scatter(xs, ys, c=times, cmap="plasma", s=20, zorder=3, alpha=0.8)
            ax.plot(xs, ys, color="#4a9eff", linewidth=1.5, alpha=0.6, zorder=2)
            cbar = plt.colorbar(sc, ax=ax)
            cbar.set_label("Mission Time [s]", color="white")
            cbar.ax.yaxis.set_tick_params(color="white")
            plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

        # Draw waypoints
        for i, wp in enumerate(self.waypoints):
            color = "#00ff88" if i < metrics["waypoints_visited"] else "#ff4444"
            ax.plot(wp[0], wp[1], "o", color=color, markersize=10, zorder=5)
            ax.annotate(
                f"WP{i}", (wp[0], wp[1]),
                textcoords="offset points", xytext=(8, 5),
                color="white", fontsize=8, fontweight="bold"
            )

        # Mark start and end
        if self.waypoints:
            ax.plot(*self.waypoints[0][:2], "^", color="#00ff88", markersize=14,
                    zorder=6, label="Start")
            ax.plot(*self.waypoints[-1][:2], "s", color="#ffaa00", markersize=12,
                    zorder=6, label="Target")

        ax.set_xlabel("Easting [m]", color="white")
        ax.set_ylabel("Northing [m]", color="white")
        ax.set_title(
            f"Aircraft Mission Trajectory — Wind Seed {self.wind_seed}\n"
            f"WPs Visited: {metrics['waypoints_visited']}/{metrics['waypoints_total']} | "
            f"Constraint Violations: {metrics['constraint_violations']} | "
            f"Time: {metrics['total_time_min']:.1f} min",
            color="white", fontsize=11
        )
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#444")
        ax.legend(facecolor="#1e2433", edgecolor="#444", labelcolor="white", loc="upper left")
        ax.grid(True, color="#333", alpha=0.5)

        path = os.path.join(self.output_dir, f"aircraft_trajectory_seed{self.wind_seed}.png")
        plt.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close()
        print(f"  [Plot] Saved: {path}")

    def _plot_energy_profile(self, plan: Plan) -> None:
        """Plot the energy profile over mission time."""
        fig, ax = plt.subplots(figsize=(10, 4))
        fig.patch.set_facecolor("#0d1117")
        ax.set_facecolor("#161b22")

        times = [s.time / 60.0 for s in plan.states]
        energies = [s.energy * 100.0 for s in plan.states]

        ax.plot(times, energies, color="#4a9eff", linewidth=2)
        ax.fill_between(times, energies, 0, alpha=0.2, color="#4a9eff")
        ax.axhline(y=5.0, color="#ff4444", linewidth=1.5, linestyle="--", label="Energy Floor (5%)")

        ax.set_xlabel("Mission Time [min]", color="white")
        ax.set_ylabel("Battery Level [%]", color="white")
        ax.set_title("Aircraft Energy Profile", color="white")
        ax.tick_params(colors="white")
        ax.set_ylim(0, 105)
        for spine in ax.spines.values():
            spine.set_edgecolor("#444")
        ax.legend(facecolor="#1e2433", edgecolor="#444", labelcolor="white")
        ax.grid(True, color="#333", alpha=0.5)

        path = os.path.join(self.output_dir, f"aircraft_energy_seed{self.wind_seed}.png")
        plt.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close()
        print(f"  [Plot] Saved: {path}")

    # -----------------------------------------------------------------------
    # Feature 3: Per-step trajectory export (CSV + JSON)
    # -----------------------------------------------------------------------

    def _save_trajectory(self, plan: Plan) -> None:
        """
        Export the planned flight path as:
          - aircraft_flight_path.csv  — tabular, one row per state
          - aircraft_flight_path.json — same data in JSON for APIs / frontend

        Columns (CSV) / keys (JSON):
          step        : planning step index
          time_sec    : mission elapsed time [s]
          x_m         : Easting position [m ENU]
          y_m         : Northing position [m ENU]
          alt_m       : Altitude [m AGL]
          heading_deg : current heading [degrees from East, CCW]
          energy_pct  : battery level [%]
          wind_u_ms   : East wind component at this position [m/s]
          wind_v_ms   : North wind component at this position [m/s]
          action_label: label of the action that produced this state
        """
        import csv as _csv
        import json as _json

        rows = []
        for i, state in enumerate(plan.states):
            x, y, alt = state.position
            heading = state.attitude[0]
            # Get live wind at this position and time
            wind_u, wind_v = self.wind.get_wind(x, y, state.time)
            # Action label: action[i-1] produced state[i]; state[0] has no action
            action_label = plan.actions[i - 1].label if i > 0 and i <= len(plan.actions) else "initial"

            rows.append({
                "step": i,
                "time_sec": round(state.time, 2),
                "x_m": round(x, 2),
                "y_m": round(y, 2),
                "alt_m": round(alt, 2),
                "heading_deg": round(heading % 360, 2),
                "energy_pct": round(state.energy * 100, 3),
                "wind_u_ms": round(wind_u, 3),
                "wind_v_ms": round(wind_v, 3),
                "action_label": action_label,
            })

        # --- CSV ---
        csv_path = os.path.join(self.output_dir, "aircraft_flight_path.csv")
        fieldnames = list(rows[0].keys()) if rows else []
        with open(csv_path, "w", newline="") as f:
            writer = _csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"  [Trajectory] CSV saved:  {csv_path} ({len(rows)} rows)")

        # --- JSON ---
        json_path = os.path.join(self.output_dir, "aircraft_flight_path.json")
        payload = {
            "mission": "aircraft",
            "wind_seed": self.wind_seed,
            "waypoints": [list(wp) for wp in self.waypoints],
            "geofence": [list(v) for v in self.geofence],
            "trajectory": rows,
        }
        with open(json_path, "w") as f:
            _json.dump(payload, f, indent=2)
        print(f"  [Trajectory] JSON saved: {json_path} ({len(rows)} states)")
