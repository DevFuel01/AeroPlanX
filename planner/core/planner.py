"""
planner.py — Unified Mission Planner
=====================================
The single shared solver loop that drives BOTH aircraft and spacecraft
mission planning.

ALGORITHM: Greedy-with-constraint-repair
-----------------------------------------
1. Generate candidate actions for the current state (domain-specific)
2. Filter candidates through ALL registered hard constraints
3. Score feasible candidates with the objective function
4. Select the highest-scoring feasible action
5. Apply the action; advance the state
6. Repeat until a terminal condition is reached
7. Return a Plan with a full constraint audit trail

DESIGN NOTE: This algorithm is NOT a global optimiser — it is a
greedy forward search with constraint-based feasibility pruning.
This is appropriate for real-time mission planning where:
  - Hard constraints must never be violated
  - The search horizon can be very long (7 days = 604,800 steps)
  - Deterministic reproducibility is required
  - Global optimality is secondary to feasibility

For the aircraft case, the "action candidates" are the next N waypoints
plus possible intermediate route corrections.
For the spacecraft case, the "action candidates" are all observation
and downlink windows currently open at time t.

AeroPlanX | Unified Mission Planning Framework
"""

from __future__ import annotations
import time as _wallclock
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from planner.core.state import MissionState
from planner.core.constraints import ConstraintChecker
from planner.core.objective import ObjectiveFunction


# ---------------------------------------------------------------------------
# Plan — Container for a completed mission plan
# ---------------------------------------------------------------------------

@dataclass
class Plan:
    """
    A completed mission plan produced by UnifiedPlanner.solve().

    Attributes
    ----------
    states : chronological list of MissionState objects (one per action)
    actions : chronological list of executed actions
    constraint_audit : full timestamped audit trail of constraint checks
    violation_count : total hard-constraint violations (must be 0 for valid plan)
    objective_score : total accumulated objective score
    elapsed_wall_sec : solver wall-clock time in seconds
    metadata : arbitrary key-value mission metadata
    """
    states: List[MissionState] = field(default_factory=list)
    actions: List[Any] = field(default_factory=list)
    constraint_audit: List[Tuple[float, str, bool, str]] = field(default_factory=list)
    violation_count: int = 0
    objective_score: float = 0.0
    elapsed_wall_sec: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def total_time(self) -> float:
        """Total mission elapsed time in seconds."""
        if self.states:
            return self.states[-1].time
        return 0.0

    @property
    def final_energy(self) -> float:
        """Energy level at end of mission."""
        if self.states:
            return self.states[-1].energy
        return 0.0

    @property
    def is_valid(self) -> bool:
        """True if zero constraint violations were recorded."""
        return self.violation_count == 0

    def summary(self) -> Dict[str, Any]:
        """Return a dictionary summary of key plan metrics."""
        return {
            "total_time_sec": round(self.total_time, 2),
            "total_time_hr": round(self.total_time / 3600, 4),
            "final_energy": round(self.final_energy, 4),
            "steps": len(self.actions),
            "constraint_violations": self.violation_count,
            "objective_score": round(self.objective_score, 4),
            "valid": self.is_valid,
            "solver_wall_sec": round(self.elapsed_wall_sec, 3),
        }

    def trajectory(self) -> List[Tuple[float, float, float, float]]:
        """
        Return time-stamped position trajectory.
        Each entry: (time_sec, x_or_lat, y_or_lon, alt_or_altkm)
        """
        return [
            (s.time, s.position[0], s.position[1], s.position[2])
            for s in self.states
        ]


# ---------------------------------------------------------------------------
# UnifiedPlanner — The single shared solver
# ---------------------------------------------------------------------------

class UnifiedPlanner:
    """
    Unified constraint-based mission planner.

    This ONE class drives both the aircraft and spacecraft planning
    modules. Domain-specific behaviour is injected via:
      - `candidate_generator` : callable(state) → list[Action]
      - `constraints`         : ConstraintChecker instance
      - `objective`           : ObjectiveFunction instance
      - `terminal_condition`  : callable(state) → bool

    Usage
    -----
    planner = UnifiedPlanner()
    plan = planner.solve(
        initial_state=state,
        candidate_generator=aircraft_mission.generate_candidates,
        constraints=checker,
        objective=MinTimeEnergyObjective(waypoints=wps),
        terminal_condition=lambda s: s.payload.get("waypoint_index") >= len(wps),
        config={"max_steps": 200, "max_wall_sec": 30.0},
    )
    """

    def __init__(self, verbose: bool = True):
        self.verbose = verbose

    def solve(
        self,
        initial_state: MissionState,
        candidate_generator: Callable[[MissionState], List[Any]],
        constraints: ConstraintChecker,
        objective: ObjectiveFunction,
        terminal_condition: Callable[[MissionState], bool],
        config: Optional[Dict[str, Any]] = None,
        post_action_hook: Optional[Callable[[MissionState, Any], MissionState]] = None,
    ) -> Plan:
        """
        Run the greedy-with-constraint-repair planning loop.

        Parameters
        ----------
        initial_state        : starting MissionState
        candidate_generator  : function mapping state → list of candidate Actions
        constraints          : ConstraintChecker with all hard constraints
        objective            : ObjectiveFunction (higher score = better action)
        terminal_condition   : function mapping state → True when mission is complete
        post_action_hook     : optional callable(state, action) → state
                               Applied AFTER each action to update domain-specific
                               state (e.g. waypoint index advancement). If None, state
                               is used as-is from action.apply_action().
        config               : dict of solver configuration overrides:
                                 max_steps      (int)   = 10000
                                 max_wall_sec   (float) = 60.0
                                 idle_action    (Action)= IdleAction()

        Returns
        -------
        Plan — a fully populated Plan object with audit trail
        """
        cfg = config or {}
        max_steps = cfg.get("max_steps", 10000)
        max_wall_sec = cfg.get("max_wall_sec", 60.0)

        # Import IdleAction for fallback
        from planner.core.action import IdleAction
        idle_fallback = cfg.get("idle_action", IdleAction(duration_sec=60.0))

        plan = Plan()
        state = initial_state.clone()
        plan.states.append(state.clone())

        t0_wall = _wallclock.time()
        total_score = 0.0

        for step in range(max_steps):
            # ── Wall-clock guard ─────────────────────────────────────────
            elapsed = _wallclock.time() - t0_wall
            if elapsed > max_wall_sec:
                if self.verbose:
                    print(f"  [Planner] Wall-clock limit {max_wall_sec}s reached at step {step}")
                break

            # ── Terminal condition ────────────────────────────────────────
            if terminal_condition(state):
                if self.verbose:
                    print(f"  [Planner] Terminal condition met at step {step}, t={state.time:.1f}s")
                break

            # ── Generate candidates ───────────────────────────────────────
            candidates = candidate_generator(state)
            if not candidates:
                if self.verbose:
                    print(f"  [Planner] No candidates at step {step}; inserting idle.")
                candidates = [idle_fallback]

            # ── Constraint filtering ──────────────────────────────────────
            feasible = []
            for action in candidates:
                # Pre-compute the action's duration with real state context
                # (ManeuverAction re-caches duration on first next_position call)
                next_state = state.apply_action(action)
                passed, violations, audit = constraints.check_all(state, action)

                # Log to plan audit trail
                for (cname, cpassed, creason) in audit:
                    plan.constraint_audit.append(
                        (state.time, cname, cpassed, creason)
                    )
                    if not cpassed:
                        plan.violation_count += 1  # Should stay 0 — violations block actions

                if passed:
                    score = objective.score(state, action, next_state)
                    feasible.append((score, action, next_state))

            # ── Select best feasible action ───────────────────────────────
            if not feasible:
                # All actions infeasible — try a longer idle to wait for windows
                long_idle = IdleAction(
                    duration_sec=cfg.get("idle_step_sec", 60.0),
                    energy_delta=+0.0002,
                    label="wait_idle",
                )
                next_state = state.apply_action(long_idle)
                passed, _, audit = constraints.check_all(state, long_idle)
                for (cname, cpassed, creason) in audit:
                    plan.constraint_audit.append((state.time, cname, cpassed, creason))
                if passed:
                    if self.verbose:
                        print(f"  [Planner] Step {step}: all candidates infeasible, idling.")
                    state = next_state
                    plan.states.append(state.clone())
                    plan.actions.append(long_idle)
                else:
                    if self.verbose:
                        print(f"  [Planner] Step {step}: even idle infeasible — mission end.")
                    break
                continue

            # Sort by score descending; pick best
            feasible.sort(key=lambda x: x[0], reverse=True)
            best_score, best_action, best_next_state = feasible[0]

            total_score += best_score
            state = best_next_state
            # Apply post-action hook (e.g. advance waypoint index)
            if post_action_hook is not None:
                state = post_action_hook(state, best_action)
            plan.states.append(state.clone())
            plan.actions.append(best_action)

            if self.verbose and step % 20 == 0:
                print(f"  [Planner] Step {step:4d} | t={state.time:8.1f}s | "
                      f"E={state.energy:.3f} | action={best_action.label!r}")

        # ── Terminal bonus ────────────────────────────────────────────────
        total_score += objective.terminal_score(state)
        plan.objective_score = total_score
        plan.elapsed_wall_sec = _wallclock.time() - t0_wall
        plan.metadata["final_step"] = state.step
        plan.metadata["final_time_sec"] = state.time

        if self.verbose:
            s = plan.summary()
            print(f"\n  [Planner] Plan complete: {s['steps']} steps, "
                  f"{s['total_time_hr']:.3f} hr, "
                  f"E_final={s['final_energy']:.3f}, "
                  f"violations={s['constraint_violations']}, "
                  f"score={s['objective_score']:.2f}")

        return plan
