"""
mission.py — Spacecraft 7-Day Mission Scheduler
=================================================
Orchestrates a 7-day CubeSat observation + downlink scheduling mission
using the UnifiedPlanner.

Mission scenario
----------------
- Satellite: 3U CubeSat in a 400 km, 51.6° inclination orbit (~ISS altitude)
- Duration: 7 days (604,800 seconds)
- Science targets: 5 ground targets of varying priority
- Ground stations: 3 globally distributed stations
- Objective: Maximise science value collected AND delivered via downlink

Key scheduling constraints
--------------------------
1. ObserveAction only during validated visibility windows (min 10° elevation)
2. DownlinkAction only during ground station contact (min 5° elevation)
3. Battery never below 5% of capacity (energy floor)
4. Payload duty cycle ≤ 40% per orbit (thermal constraint)
5. Slew feasibility: ≤ 1 deg/s for 3U reaction wheel

AeroPlanX | Unified Mission Planning Framework
"""

from __future__ import annotations
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from planner.core.state import MissionState
from planner.core.action import ObserveAction, DownlinkAction, IdleAction
from planner.core.constraints import (
    ConstraintChecker,
    EnergyFloorConstraint,
    MissionTimeConstraint,
    VisibilityWindowConstraint,
    ContactWindowConstraint,
    SlewFeasibilityConstraint,
    PowerDutyCycleConstraint,
)
from planner.core.objective import MaxScienceValueObjective
from planner.core.planner import UnifiedPlanner, Plan
from planner.spacecraft.orbit import (
    KeplerianElements, OrbitPropagator, OrbitPoint
)
from planner.spacecraft.visibility import (
    VisibilityComputer, GroundLocation, VisibilityWindow
)
from planner.core.weight_tuner import WeightTuner


# ---------------------------------------------------------------------------
# Default Mission Scenario
# ---------------------------------------------------------------------------

MISSION_DURATION_SEC = 7 * 24 * 3600   # 7 days
ORBIT_TRACK_DT = 60.0                  # 60-second propagation steps

# Default orbital elements: 400 km, 51.6° inclination, near-circular
DEFAULT_ELEMENTS = KeplerianElements(
    semi_major_axis_m=6771000.0,
    eccentricity=0.0001,
    inclination_deg=51.6,
    raan_deg=45.0,
    arg_perigee_deg=0.0,
    mean_anomaly_deg=0.0,
    epoch_sec=0.0,
)

# Science targets (diverse geographic coverage)
DEFAULT_TARGETS = [
    GroundLocation("Amazon_Basin",   lat=-3.5,  lon=-60.0, min_elevation=10.0, science_priority=2.0),
    GroundLocation("Sahara_Desert",  lat=23.0,  lon=13.0,  min_elevation=10.0, science_priority=1.5),
    GroundLocation("Arctic_Ice",     lat=75.0,  lon=0.0,   min_elevation=10.0, science_priority=2.5),
    GroundLocation("Pacific_Ocean",  lat=0.0,   lon=-150.0,min_elevation=10.0, science_priority=1.0),
    GroundLocation("Himalayas",      lat=28.0,  lon=85.0,  min_elevation=10.0, science_priority=1.8),
]

# Ground stations (global network)
DEFAULT_STATIONS = [
    GroundLocation("Svalbard_GS",    lat=78.2,  lon=15.4,  min_elevation=5.0),
    GroundLocation("Singapore_GS",   lat=1.3,   lon=103.8, min_elevation=5.0),
    GroundLocation("Santiago_GS",    lat=-33.5, lon=-70.6, min_elevation=5.0),
]

# CubeSat power budget (normalised, 1.0 = full battery)
SC_ENERGY_CAPACITY = 30.0   # Wh (typical 3U CubeSat)
SC_POWER_SOLAR = 3.0        # W (BOL solar panel output in sunlight)
SC_POWER_PASSIVE = 0.5      # W (baseline bus power)
# Normalised charging rate during sunlight (approx 35% sunlit fraction for 400 km, 51.6°)
SC_CHARGE_RATE = (SC_POWER_SOLAR - SC_POWER_PASSIVE) / (SC_ENERGY_CAPACITY * 3600) * 60  # per 60s
SC_IDLE_ENERGY_DELTA = SC_CHARGE_RATE  # net energy gain per second of idle (sunlit average)


# ---------------------------------------------------------------------------
# Spacecraft Mission
# ---------------------------------------------------------------------------

class SpacecraftMission:
    """
    7-day CubeSat mission planner using the UnifiedPlanner.

    Parameters
    ----------
    elements    : KeplerianElements — orbital parameters
    targets     : list of GroundLocation — science targets
    stations    : list of GroundLocation — downlink stations
    output_dir  : directory to save plots and results
    verbose     : print planner progress
    """

    def __init__(
        self,
        elements: KeplerianElements = None,
        targets: List[GroundLocation] = None,
        stations: List[GroundLocation] = None,
        output_dir: str = "outputs",
        verbose: bool = True,
        power_degradation: float = 1.0,  # 1.0 = nominal, 0.8 = 20% loss
        pointing_error: float = 0.0,     # degrees off-pointing
    ):
        self.elements = elements or DEFAULT_ELEMENTS
        self.targets = targets or DEFAULT_TARGETS
        self.stations = stations or DEFAULT_STATIONS
        self.output_dir = output_dir
        self.verbose = verbose
        self.power_degradation = power_degradation
        self.pointing_error = pointing_error
        os.makedirs(output_dir, exist_ok=True)

        print(f"\n[SpacecraftMission] Orbit: {self.elements.altitude_km:.1f} km, "
              f"{self.elements.inclination_deg}° incl. | "
              f"Period: {self.elements.period_sec/60:.1f} min | "
              f"Mission: 7 days ({MISSION_DURATION_SEC/3600:.0f} hr)")

    def _propagate_orbit(self) -> List[OrbitPoint]:
        """Propagate the orbit for 7 days at 60-second intervals."""
        print("  [Orbit] Propagating 7-day ground track...")
        propagator = OrbitPropagator(self.elements)
        track = propagator.propagate(
            t_start=0.0,
            t_end=MISSION_DURATION_SEC,
            dt=ORBIT_TRACK_DT,
        )
        print(f"  [Orbit] Ground track: {len(track)} points, "
              f"{len(track) * ORBIT_TRACK_DT / 3600:.1f} hr coverage")
        return track

    def _compute_windows(
        self, track: List[OrbitPoint]
    ) -> Tuple[Dict, Dict]:
        """Compute all visibility and contact windows from the orbit track."""
        print("  [Visibility] Computing observation and downlink windows...")
        computer = VisibilityComputer(track)
        target_windows = computer.compute_target_windows(self.targets)
        station_windows = computer.compute_station_windows(self.stations)
        return target_windows, station_windows

    def _build_initial_state(self, orbit_period: float) -> MissionState:
        """Construct initial spacecraft state."""
        return MissionState(
            position=(0.0, 0.0, self.elements.altitude_km),  # (lat, lon, alt_km)
            energy=0.8,  # Start at 80% battery (typical post-launch)
            time=0.0,
            attitude=(0.0, 0.0, 0.0),  # Nadir pointing
            payload={
                "science_collected": 0.0,
                "science_delivered": 0.0,
                "data_buffer": 0.0,
                "obs_log": [],
                "dl_log": [],
                "orbit_period": orbit_period,
                "active_time_in_orbit": 0.0,
                "current_orbit_number": 0,
            },
        )

    def _build_candidate_generator(
        self,
        target_windows: Dict[str, List[VisibilityWindow]],
        station_windows: Dict[str, List[VisibilityWindow]],
        orbit_period: float,
    ):
        """
        Build a candidate generator function for the spacecraft mission.

        At each timestep t, find all currently-open windows and propose
        the corresponding actions as candidates.

        Also generates an IdleAction as a fallback charging option.
        """
        # Build flat time-indexed window lists for fast lookup
        # Each entry: (t_start, t_end, name, type, priority, science_per_sec, dur)
        obs_windows_flat = []
        for tgt in self.targets:
            for win in target_windows.get(tgt.name, []):
                obs_windows_flat.append({
                    "t_start": win.t_start,
                    "t_end": win.t_end,
                    "name": win.location_name,
                    "priority": tgt.science_priority,
                    "max_el": win.max_elevation,
                })

        dl_windows_flat = []
        for sta in self.stations:
            for win in station_windows.get(sta.name, []):
                dl_windows_flat.append({
                    "t_start": win.t_start,
                    "t_end": win.t_end,
                    "name": win.location_name,
                })

        def generate(state: MissionState) -> List:
            t = state.time
            candidates = []

            # Check which observation windows are active right now
            for win in obs_windows_flat:
                if win["t_start"] <= t <= win["t_end"] - 60.0:
                    # Robustness: reduce effective window by pointing error settling time
                    settling_time = self.pointing_error * 5.0  # 5s per degree error
                    avail = min(win["t_end"] - t, 300.0) - settling_time

                    if avail >= 60.0:
                        # Estimate slew angle from current attitude
                        slew = abs(state.attitude[1]) + win["max_el"] * 0.3
                        slew = min(slew, 25.0)
                        candidates.append(ObserveAction(
                            target_id=win["name"],
                            obs_duration=avail,
                            science_value_per_sec=win["priority"],
                            energy_rate=0.0008,
                            slew_angle=slew,
                        ))

            # Check which downlink windows are active right now
            for win in dl_windows_flat:
                if win["t_start"] <= t <= win["t_end"] - 30.0:
                    avail = min(win["t_end"] - t, win["t_end"] - win["t_start"])
                    if avail >= 30.0 and state.payload.get("data_buffer", 0) > 0:
                        candidates.append(DownlinkAction(
                            station_id=win["name"],
                            contact_duration=avail,
                            downlink_rate=15.0,
                            energy_rate=0.0005,
                        ))

            # Always allow Idle (recharge)
            # Robustness: scale recharge rate by power degradation factor
            # Base recharge = 0.001 units/sec (0.1% of battery/sec)
            recharge_rate = 0.001 * self.power_degradation

            candidates.append(IdleAction(
                duration_sec=60.0,
                energy_delta=recharge_rate * 60.0,
                label="charge_idle",
            ))

            return candidates

        return generate

    def _build_constraints(
        self,
        target_windows: Dict,
        station_windows: Dict,
    ) -> ConstraintChecker:
        """Assemble the spacecraft constraint suite."""
        # Convert VisibilityWindow lists to (t_start, t_end) tuples for checker
        vis_dict = {
            name: [(w.t_start, w.t_end) for w in wins]
            for name, wins in target_windows.items()
        }
        contact_dict = {
            name: [(w.t_start, w.t_end) for w in wins]
            for name, wins in station_windows.items()
        }

        return ConstraintChecker([
            EnergyFloorConstraint(floor=0.05),
            MissionTimeConstraint(max_time_sec=MISSION_DURATION_SEC),
            VisibilityWindowConstraint(vis_dict),
            ContactWindowConstraint(contact_dict),
            SlewFeasibilityConstraint(max_slew_rate_deg_per_sec=1.0),
            PowerDutyCycleConstraint(max_duty_cycle=0.40),
        ])

    def _terminal_condition(self, state: MissionState) -> bool:
        """Mission ends at 7-day mark."""
        return state.time >= MISSION_DURATION_SEC

    def run(self, save_plots: bool = True) -> Tuple[Plan, Dict]:
        """
        Execute the 7-day spacecraft mission using the UnifiedPlanner.

        Returns
        -------
        plan    : completed Plan object
        metrics : dict of performance metrics
        """
        print("\n" + "=" * 60)
        print("  SPACECRAFT 7-DAY MISSION PLANNING")
        print("=" * 60)

        # Step 1: Propagate orbit
        track = self._propagate_orbit()

        # Step 2: Compute visibility windows
        target_windows, station_windows = self._compute_windows(track)

        # Step 3: Build planning components
        orbit_period = self.elements.period_sec
        initial_state = self._build_initial_state(orbit_period)
        constraints = self._build_constraints(target_windows, station_windows)

        target_priorities = {t.name: t.science_priority for t in self.targets}
        objective = MaxScienceValueObjective(
            w_observe=1.0,
            w_downlink=1.5,
            w_idle=0.001,
            w_soft=0.5,
            w_miss_obs=30.0,
            w_miss_dl=20.0,
            target_priorities=target_priorities,
        )
        objective.attach_constraints(constraints)  # Enable soft penalty scoring

        # Build flat window lists for the objective's missed-window penalty
        # and high-value downlink prioritization (Features 2 & 3)
        obs_windows_flat = [
            {"t_start": w.t_start, "t_end": w.t_end,
             "priority": tgt.science_priority, "name": w.location_name}
            for tgt in self.targets
            for w in target_windows.get(tgt.name, [])
        ]
        dl_windows_flat = [
            {"t_start": w.t_start, "t_end": w.t_end, "name": w.location_name}
            for sta in self.stations
            for w in station_windows.get(sta.name, [])
        ]
        objective.attach_windows(obs_windows_flat, dl_windows_flat)

        generator = self._build_candidate_generator(
            target_windows, station_windows, orbit_period
        )

        # Step 4: Run the shared planner
        planner = UnifiedPlanner(verbose=self.verbose)
        plan = planner.solve(
            initial_state=initial_state,
            candidate_generator=generator,
            constraints=constraints,
            objective=objective,
            terminal_condition=self._terminal_condition,
            config={
                "max_steps": 15000,
                "max_wall_sec": 120.0,
                "idle_step_sec": 60.0,
            },
        )

        # Step 5: Compute metrics + plots
        metrics = self._compute_metrics(plan, target_windows, station_windows)
        if save_plots:
            self._plot_timeline(plan, track)
            self._plot_energy_and_science(plan)
            self._plot_ground_track(track, target_windows, station_windows)

        # Feature 1: Full 7-day schedule export (CSV + JSON)
        self._save_schedule(plan, target_windows, station_windows)

        # AI-Assisted Feature: Heuristic Weight Tuning
        tuner = WeightTuner(verbose=self.verbose)
        tuning_result = tuner.analyse_spacecraft(
            plan=plan,
            objective=objective,
            target_windows=target_windows,
            station_windows=station_windows,
            apply=False
        )
        metrics["tuning_suggestions"] = tuning_result

        return plan, metrics

    def _compute_metrics(
        self,
        plan: Plan,
        target_windows: Dict,
        station_windows: Dict,
    ) -> Dict:
        """Extract spacecraft mission performance metrics."""
        final = plan.states[-1] if plan.states else MissionState()

        total_windows = sum(len(v) for v in target_windows.values())
        total_contacts = sum(len(v) for v in station_windows.values())

        obs_log = final.payload.get("obs_log", [])
        dl_log = final.payload.get("dl_log", [])

        science_collected = final.payload.get("science_collected", 0.0)
        science_delivered = final.payload.get("science_delivered", 0.0)
        efficiency = (science_delivered / science_collected * 100) if science_collected > 0 else 0.0

        violation_counts = {}
        for (t, cname, passed, reason) in plan.constraint_audit:
            if not passed:
                violation_counts[cname] = violation_counts.get(cname, 0) + 1

        return {
            "domain": "spacecraft",
            "mission_duration_days": round(plan.total_time / 86400, 3),
            "total_steps": len(plan.actions),
            "orbit_altitude_km": round(self.elements.altitude_km, 1),
            "orbit_period_min": round(self.elements.period_sec / 60, 2),
            "orbits_completed": round(plan.total_time / self.elements.period_sec, 1),
            "observation_windows_available": total_windows,
            "observations_executed": len(obs_log),
            "downlink_contacts_available": total_contacts,
            "downlinks_executed": len(dl_log),
            "science_collected": round(science_collected, 2),
            "science_delivered": round(science_delivered, 2),
            "delivery_efficiency_pct": round(efficiency, 2),
            "final_battery": round(final.energy, 4),
            "constraint_violations": plan.violation_count,
            "violation_breakdown": violation_counts,
            "objective_score": round(plan.objective_score, 2),
        }

    def _plot_timeline(self, plan: Plan, track: List[OrbitPoint]) -> None:
        """Generate 7-day Gantt-style mission timeline plot."""
        fig, ax = plt.subplots(figsize=(16, 7))
        fig.patch.set_facecolor("#0d1117")
        ax.set_facecolor("#161b22")

        # Extract action timeline
        action_records = []
        for i, (state, action) in enumerate(zip(plan.states[:-1], plan.actions)):
            action_records.append({
                "t_start": state.time,
                "t_end": state.time + action.duration,
                "label": action.label,
                "type": type(action).__name__,
            })

        # Y-axis lanes per action type
        type_lane = {
            "ObserveAction": 3,
            "DownlinkAction": 2,
            "IdleAction": 1,
            "ManeuverAction": 0,
        }
        type_color = {
            "ObserveAction": "#00d4ff",
            "DownlinkAction": "#ff9900",
            "IdleAction": "#444455",
            "ManeuverAction": "#88ff88",
        }
        type_label = {
            "ObserveAction": "Observe",
            "DownlinkAction": "Downlink",
            "IdleAction": "Idle/Charge",
            "ManeuverAction": "Maneuver",
        }

        for rec in action_records:
            lane = type_lane.get(rec["type"], 0)
            color = type_color.get(rec["type"], "#888888")
            t_s = rec["t_start"] / 3600  # hours
            t_e = rec["t_end"] / 3600
            ax.barh(lane, t_e - t_s, left=t_s, height=0.6,
                    color=color, alpha=0.8, edgecolor="none")

        # Day markers
        for day in range(1, 8):
            ax.axvline(x=day * 24, color="#333", linewidth=1, linestyle="--")
            ax.text(day * 24 - 0.5, 3.7, f"Day {day}", color="#666", fontsize=8)

        ax.set_yticks(list(type_lane.values()))
        ax.set_yticklabels([type_label[k] for k in type_lane.keys()], color="white")
        ax.set_xlabel("Mission Time [hours]", color="white")
        ax.set_title("7-Day Spacecraft Mission Timeline", color="white", fontsize=13)
        ax.set_xlim(0, 7 * 24)
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#444")
        ax.grid(axis="x", color="#222", alpha=0.5)

        # Legend
        patches = [mpatches.Patch(color=c, label=type_label[t])
                   for t, c in type_color.items()]
        ax.legend(handles=patches, facecolor="#1e2433", edgecolor="#444",
                  labelcolor="white", loc="upper right")

        path = os.path.join(self.output_dir, "spacecraft_timeline.png")
        plt.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close()
        print(f"  [Plot] Saved: {path}")

    def _plot_energy_and_science(self, plan: Plan) -> None:
        """Plot energy profile and cumulative science value over 7 days."""
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
        fig.patch.set_facecolor("#0d1117")

        times_hr = [s.time / 3600 for s in plan.states]
        energies = [s.energy * 100 for s in plan.states]
        sci_collected = [s.payload.get("science_collected", 0) for s in plan.states]
        sci_delivered = [s.payload.get("science_delivered", 0) for s in plan.states]

        for ax in (ax1, ax2):
            ax.set_facecolor("#161b22")
            ax.tick_params(colors="white")
            for spine in ax.spines.values():
                spine.set_edgecolor("#444")
            ax.grid(color="#222", alpha=0.5)

        ax1.plot(times_hr, energies, color="#4a9eff", linewidth=1.5, label="Battery [%]")
        ax1.fill_between(times_hr, energies, 0, alpha=0.15, color="#4a9eff")
        ax1.axhline(5.0, color="#ff4444", linewidth=1, linestyle="--", label="Floor (5%)")
        ax1.set_ylabel("Battery [%]", color="white")
        ax1.set_ylim(0, 105)
        ax1.legend(facecolor="#1e2433", edgecolor="#444", labelcolor="white")
        ax1.set_title("Spacecraft Energy & Science Value — 7-Day Mission", color="white")

        ax2.plot(times_hr, sci_collected, color="#00ff88", linewidth=1.5, label="Science Collected")
        ax2.plot(times_hr, sci_delivered, color="#ff9900", linewidth=1.5, label="Science Delivered")
        ax2.fill_between(times_hr, sci_delivered, 0, alpha=0.15, color="#ff9900")
        ax2.set_ylabel("Cumulative Science Value [AU]", color="white")
        ax2.set_xlabel("Mission Time [hours]", color="white")
        ax2.legend(facecolor="#1e2433", edgecolor="#444", labelcolor="white")

        for day in range(1, 8):
            ax1.axvline(day * 24, color="#333", linewidth=0.8, linestyle="--")
            ax2.axvline(day * 24, color="#333", linewidth=0.8, linestyle="--")

        path = os.path.join(self.output_dir, "spacecraft_energy_science.png")
        plt.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close()
        print(f"  [Plot] Saved: {path}")

    def _plot_ground_track(
        self,
        track: List[OrbitPoint],
        target_windows: Dict,
        station_windows: Dict,
    ) -> None:
        """Plot the first 24 hours of ground track with targets and stations."""
        fig, ax = plt.subplots(figsize=(16, 8))
        fig.patch.set_facecolor("#0d1117")
        ax.set_facecolor("#0a1628")

        # Filter to first day
        one_day = [p for p in track if p.time <= 86400]
        if one_day:
            lons = [p.lon for p in one_day]
            lats = [p.lat for p in one_day]
            times = [p.time for p in one_day]
            sc = ax.scatter(lons, lats, c=times, cmap="plasma", s=4, alpha=0.7, zorder=3)
            cbar = plt.colorbar(sc, ax=ax)
            cbar.set_label("Time [s]", color="white")
            cbar.ax.yaxis.set_tick_params(color="white")
            plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

        # Plot targets
        for tgt in self.targets:
            ax.plot(tgt.lon, tgt.lat, "*", color="#00d4ff", markersize=14, zorder=5)
            ax.annotate(tgt.name.replace("_", "\n"), (tgt.lon, tgt.lat),
                        textcoords="offset points", xytext=(5, 5),
                        color="#00d4ff", fontsize=7, fontweight="bold")

        # Plot ground stations
        for sta in self.stations:
            ax.plot(sta.lon, sta.lat, "^", color="#ff9900", markersize=12, zorder=5)
            ax.annotate(sta.name.replace("_GS", ""), (sta.lon, sta.lat),
                        textcoords="offset points", xytext=(5, -12),
                        color="#ff9900", fontsize=7)

        ax.set_xlim(-180, 180)
        ax.set_ylim(-90, 90)
        ax.set_xlabel("Longitude [°]", color="white")
        ax.set_ylabel("Latitude [°]", color="white")
        ax.set_title("Spacecraft Ground Track — Day 1 of 7", color="white", fontsize=12)
        ax.tick_params(colors="white")
        ax.grid(color="#222", alpha=0.5)
        for spine in ax.spines.values():
            spine.set_edgecolor("#444")

        # Grid lines for globe reference
        for lat_line in range(-90, 91, 30):
            ax.axhline(lat_line, color="#2a3a5a", linewidth=0.5, alpha=0.8)
        for lon_line in range(-180, 181, 30):
            ax.axvline(lon_line, color="#2a3a5a", linewidth=0.5, alpha=0.8)

        path = os.path.join(self.output_dir, "spacecraft_ground_track.png")
        plt.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close()
        print(f"  [Plot] Saved: {path}")

    # -----------------------------------------------------------------------
    # Feature 1: Full 7-day schedule export (CSV + JSON)
    # -----------------------------------------------------------------------

    def _save_schedule(
        self,
        plan: Plan,
        target_windows: Dict,
        station_windows: Dict,
    ) -> None:
        """
        Export the full 7-day planned schedule as:
          - spacecraft_schedule.csv  — tabular, one row per planning step
          - spacecraft_schedule.json — enriched JSON with window evidence

        CSV columns:
          step            : planning step index
          time_sec        : mission elapsed time [s]
          day             : mission day number (1-7)
          action_type     : Observe / Downlink / Idle
          target_id       : target or station name (blank for Idle)
          obs_duration_s  : observation/downlink duration [s]
          science_value   : science collected this step (0 for non-Observe)
          energy_pct      : battery level [%] after this action
          data_buffer     : onboard data buffer level after this step
          constraint_ok   : True if no constraint violation at this step
        """
        import csv as _csv
        import json as _json

        # Build violation set (step → violated) from audit log
        violated_steps: set = set()
        for (t_viol, cname, passed, reason) in plan.constraint_audit:
            if not passed:
                # Find nearest state index
                for i, s in enumerate(plan.states):
                    if abs(s.time - t_viol) < 1.0:
                        violated_steps.add(i)
                        break

        rows = []
        for i, (state, action) in enumerate(zip(plan.states[:-1], plan.actions)):
            action_type = type(action).__name__.replace("Action", "")
            target_id = getattr(action, "target_id",
                        getattr(action, "station_id", ""))
            science_val = getattr(action, "total_science", 0.0)
            next_state = plan.states[i + 1]

            rows.append({
                "step": i,
                "time_sec": round(state.time, 1),
                "day": int(state.time // 86400) + 1,
                "action_type": action_type,
                "target_id": target_id or "",
                "obs_duration_s": round(action.duration, 1),
                "science_value": round(float(science_val), 3),
                "energy_pct": round(next_state.energy * 100, 3),
                "data_buffer": round(next_state.payload.get("data_buffer", 0.0), 2),
                "constraint_ok": str(i not in violated_steps),
            })

        # --- CSV ---
        csv_path = os.path.join(self.output_dir, "spacecraft_schedule.csv")
        fieldnames = list(rows[0].keys()) if rows else []
        with open(csv_path, "w", newline="") as f:
            writer = _csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"  [Schedule] CSV saved:  {csv_path} ({len(rows)} steps)")

        # --- JSON (enriched with window evidence) ---
        # Summarise visibility windows per target for contact evidence
        vis_evidence = {}
        for tgt in self.targets:
            wins = target_windows.get(tgt.name, [])
            vis_evidence[tgt.name] = [
                {"t_start": round(w.t_start, 1),
                 "t_end": round(w.t_end, 1),
                 "duration_s": round(w.t_end - w.t_start, 1),
                 "max_elevation_deg": round(w.max_elevation, 2)}
                for w in wins
            ]

        contact_evidence = {}
        for sta in self.stations:
            wins = station_windows.get(sta.name, [])
            contact_evidence[sta.name] = [
                {"t_start": round(w.t_start, 1),
                 "t_end": round(w.t_end, 1),
                 "duration_s": round(w.t_end - w.t_start, 1),
                 "max_elevation_deg": round(w.max_elevation, 2)}
                for w in wins
            ]

        payload = {
            "mission": "spacecraft",
            "mission_duration_days": 7,
            "orbit_altitude_km": round(self.elements.altitude_km, 1),
            "inclination_deg": self.elements.inclination_deg,
            "targets": [
                {"name": t.name, "lat": t.lat, "lon": t.lon,
                 "science_priority": t.science_priority}
                for t in self.targets
            ],
            "ground_stations": [
                {"name": s.name, "lat": s.lat, "lon": s.lon}
                for s in self.stations
            ],
            "visibility_windows": vis_evidence,
            "contact_windows": contact_evidence,
            "schedule": rows,
        }

        json_path = os.path.join(self.output_dir, "spacecraft_schedule.json")
        with open(json_path, "w") as f:
            _json.dump(payload, f, indent=2)
        print(f"  [Schedule] JSON saved: {json_path} ({len(rows)} steps)")
