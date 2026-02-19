"""
objective.py — Mission Objective Functions
==========================================
Defines the scoring functions used by the unified planner to rank
feasible actions. Each objective returns a scalar score where
HIGHER = BETTER (the planner maximises).

AeroPlanX | Unified Mission Planning Framework
"""

from __future__ import annotations
import math
from abc import ABC, abstractmethod
from typing import Any, Optional, Tuple


# ---------------------------------------------------------------------------
# Abstract Base Objective
# ---------------------------------------------------------------------------

class ObjectiveFunction(ABC):
    """
    Abstract base for all mission objective functions.

    The planner calls `score(state, action, next_state)` for every
    feasible action and selects the one with the highest score.
    """
    name: str = "base_objective"

    @abstractmethod
    def score(self, state: Any, action: Any, next_state: Any) -> float:
        """
        Compute the score for taking `action` from `state`, resulting in `next_state`.

        Returns
        -------
        float — higher is better. The planner maximises this value.
        """

    def terminal_score(self, final_state: Any) -> float:
        """
        Optional terminal bonus/penalty applied to the final plan state.
        Default: 0.0 (no terminal adjustment).
        """
        return 0.0

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"


# ---------------------------------------------------------------------------
# Soft Penalty Mixin — Graduated warning near constraint boundaries
# ---------------------------------------------------------------------------

class SoftPenaltyMixin:
    """
    Mixin that adds a soft constraint-proximity penalty to any ObjectiveFunction.

    How it works
    ------------
    Each Constraint subclass implements `margin(state, action) -> float`:
      - 1.0  = far from the hard limit  (no penalty)
      - 0.0  = exactly at the hard limit (maximum penalty)

    ConstraintChecker.soft_penalty_total() aggregates these margins into
    a single weighted penalty score. This mixin subtracts that penalty
    from the raw objective score, giving the planner a smooth gradient
    signal to steer away from constraint boundaries BEFORE they bite.

    Effect: feasible actions that approach a limit receive a lower score
    than equivalent actions that stay well within all limits — without
    ever needing to reject (hard-constrain) those actions.

    Parameters
    ----------
    w_soft : float
        Weight applied to the total soft penalty. Default 1.0.
        Higher values make the planner more conservative (stays further
        from limits). Lower values prioritise raw objective performance.
    """
    w_soft: float = 1.0

    def soft_penalty(self, state: Any, action: Any, constraints: Optional[Any] = None) -> float:
        """
        Compute the scaled soft penalty for (state, action).

        Parameters
        ----------
        state       : current MissionState
        action      : candidate Action being evaluated
        constraints : ConstraintChecker instance (passed by planner)
                      If None, returns 0.0 (no penalty).

        Returns
        -------
        float — penalty to subtract from the score (>= 0).
        """
        if constraints is None:
            return 0.0
        return self.w_soft * constraints.soft_penalty_total(state, action)




# ---------------------------------------------------------------------------
# Aircraft Objective: Minimise Time + Weighted Energy
# ---------------------------------------------------------------------------

class MinTimeEnergyObjective(SoftPenaltyMixin, ObjectiveFunction):
    """
    Aircraft mission objective: arrive at all waypoints while minimising
    total mission time and energy expenditure.

    Score = –(w_t × Δt + w_e × |ΔE|) + w_progress × dist_reduction
            – w_soft × soft_penalty

    The soft_penalty term penalises actions that push the state close
    to any hard constraint boundary (energy floor, time limit, turn rate,
    bank angle), providing a smooth gradient away from risky states.

    Parameters
    ----------
    w_time    : weight on time cost [0, 1]
    w_energy  : weight on energy cost [0, 1]
    w_progress: weight on waypoint progress bonus
    w_soft    : weight on soft constraint proximity penalty
    waypoints : ordered list of (x, y, alt) waypoints to visit
    """
    name = "MinTimeEnergy"

    def __init__(
        self,
        w_time: float = 0.5,
        w_energy: float = 0.5,
        w_progress: float = 2.0,
        w_soft: float = 1.0,
        waypoints: list = None,
    ):
        self.w_time = w_time
        self.w_energy = w_energy
        self.w_progress = w_progress
        self.w_soft = w_soft
        self.waypoints = waypoints or []

    def _next_waypoint(self, state: Any) -> Tuple[float, float, float]:
        """Return the next unvisited waypoint."""
        wp_idx = state.payload.get("waypoint_index", 0)
        if wp_idx < len(self.waypoints):
            return self.waypoints[wp_idx]
        return state.position  # At goal — stay put

    def _dist(self, a: Tuple, b: Tuple) -> float:
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a[:2], b[:2])))

    def score(self, state: Any, action: Any, next_state: Any) -> float:
        # Penalise time and energy cost
        time_cost = self.w_time * action.duration
        energy_cost = self.w_energy * abs(action.delta_energy)

        # Reward progress toward next waypoint
        target_wp = self._next_waypoint(state)
        dist_before = self._dist(state.position, target_wp)
        dist_after = self._dist(next_state.position, target_wp)
        progress = self.w_progress * max(0.0, dist_before - dist_after)

        # Soft constraint proximity penalty (graduated warning near limits)
        penalty = self.soft_penalty(state, action, getattr(self, "_constraints", None))

        return -time_cost - energy_cost + progress - penalty

    def attach_constraints(self, constraints: Any) -> None:
        """Attach the ConstraintChecker so score() can compute soft penalties."""
        self._constraints = constraints

    def terminal_score(self, final_state: Any) -> float:
        """Bonus for completing all waypoints; penalty for uncompleted ones."""
        wp_idx = final_state.payload.get("waypoint_index", 0)
        completed = wp_idx
        total = len(self.waypoints)
        remaining = total - completed
        # +100 per waypoint completed, -200 per waypoint missed
        return 100.0 * completed - 200.0 * remaining


# ---------------------------------------------------------------------------
# Spacecraft Objective: Maximise Science Value Delivered
# ---------------------------------------------------------------------------

class MaxScienceValueObjective(SoftPenaltyMixin, ObjectiveFunction):
    """
    Spacecraft mission objective: maximise total science value collected
    AND successfully downlinked to ground stations.

    Score = w_obs × science_collected
           + w_dl  × science_delivered × priority_boost
           - w_idle × duration
           - w_miss_obs × <1 if idling through open obs window>
           - w_miss_dl  × <1 if idling through open DL window with data>
           - w_soft × soft_penalty

    The soft_penalty term penalises actions approaching the energy floor
    or duty cycle limits, steering the planner toward conservative ops.

    Priority boost (Feature 3): when downlinking, the score is multiplied
    by (1 + avg_priority_of_buffered_data), so the planner preferentially
    schedules downlinks when high-value observation data is in the buffer.

    Missed-window penalties (Feature 2): when an IdleAction is scored, we
    check whether open observation or downlink windows are being wasted.
    If so, a penalty is subtracted — giving the planner an opportunity-cost
    signal to prefer productive actions over idle charging.

    Parameters
    ----------
    w_observe   : weight on observation (collection) value
    w_downlink  : weight on downlink (delivery) value
    w_idle      : penalty weight per second of idle time
    w_soft      : weight on soft constraint proximity penalty
    w_miss_obs  : penalty per missed observation window (idle opportunity cost)
    w_miss_dl   : penalty per missed downlink window (idle opportunity cost)
    target_priorities : dict mapping target_id → priority multiplier
    """
    name = "MaxScienceValue"

    def __init__(
        self,
        w_observe: float = 1.0,
        w_downlink: float = 1.5,
        w_idle: float = 0.001,
        w_soft: float = 0.5,
        w_miss_obs: float = 30.0,
        w_miss_dl: float = 20.0,
        target_priorities: dict = None,
    ):
        self.w_observe = w_observe
        self.w_downlink = w_downlink
        self.w_idle = w_idle
        self.w_soft = w_soft
        self.w_miss_obs = w_miss_obs
        self.w_miss_dl = w_miss_dl
        self.target_priorities = target_priorities or {}
        # Window data attached by attach_windows()
        self._obs_windows: list = []    # flat list of (t_start, t_end, priority)
        self._dl_windows: list = []     # flat list of (t_start, t_end)

    def attach_windows(
        self,
        obs_windows_flat: list,
        dl_windows_flat: list,
    ) -> None:
        """
        Attach pre-computed window data so score() can detect missed windows.

        Parameters
        ----------
        obs_windows_flat : list of dicts with keys t_start, t_end, priority
        dl_windows_flat  : list of dicts with keys t_start, t_end
        """
        self._obs_windows = obs_windows_flat
        self._dl_windows = dl_windows_flat

    def _avg_buffer_priority(self, state: Any) -> float:
        """
        Estimate the average science priority of data currently in the buffer.

        obs_log is a list of target_id strings (one per observation).
        We look up each target's priority from `self.target_priorities` and
        compute the mean — higher values mean the buffer holds high-value data,
        boosting the downlink score (Feature 3).
        """
        obs_log = state.payload.get("obs_log", [])
        buffer = state.payload.get("data_buffer", 0.0)
        if not obs_log or buffer <= 0:
            return 1.0  # Neutral multiplier when buffer is empty

        priorities = [
            self.target_priorities.get(str(tid), 1.0)
            for tid in obs_log
            if isinstance(tid, str)
        ]
        if not priorities:
            return 1.0
        return sum(priorities) / len(priorities)

    def _missed_window_penalty(self, state: Any, action: Any) -> float:
        """
        Compute opportunity-cost penalty when an IdleAction wastes an open window.

        Returns w_miss_obs if idling through an open observation window.
        Returns w_miss_dl  if idling through an open downlink window with buffered data.
        Returns 0.0 otherwise (including for non-Idle actions).
        """
        from planner.core.action import IdleAction
        if not isinstance(action, IdleAction):
            return 0.0

        t = state.time
        penalty = 0.0

        # Check observation windows
        for win in self._obs_windows:
            t_s = win.get("t_start", 0)
            t_e = win.get("t_end", 0)
            if t_s <= t <= t_e - 60.0:
                penalty += self.w_miss_obs
                break  # One obs-window miss is enough

        # Check downlink windows (only penalise if buffer is non-empty)
        if state.payload.get("data_buffer", 0.0) > 0:
            for win in self._dl_windows:
                t_s = win.get("t_start", 0)
                t_e = win.get("t_end", 0)
                if t_s <= t <= t_e - 30.0:
                    penalty += self.w_miss_dl
                    break  # One DL-window miss is enough

        return penalty

    def score(self, state: Any, action: Any, next_state: Any) -> float:
        from planner.core.action import ObserveAction, DownlinkAction, IdleAction

        if isinstance(action, ObserveAction):
            priority = self.target_priorities.get(action.target_id, 1.0)
            raw = self.w_observe * action.total_science * priority

        elif isinstance(action, DownlinkAction):
            buffer = state.payload.get("data_buffer", 0.0)
            delivered = min(buffer, action.downlink_rate * action.duration)
            # Feature 3: boost score when downlinking high-value buffered science
            priority_boost = 1.0 + max(0.0, self._avg_buffer_priority(state) - 1.0)
            raw = self.w_downlink * delivered * priority_boost

        elif isinstance(action, IdleAction):
            energy_bonus = 50.0 * max(0.0, action.delta_energy)
            raw = -self.w_idle * action.duration + energy_bonus
            # Feature 2: penalise idling through open windows (opportunity cost)
            raw -= self._missed_window_penalty(state, action)

        else:
            raw = -self.w_idle * action.duration

        # Subtract soft proximity penalty
        penalty = self.soft_penalty(state, action, getattr(self, "_constraints", None))
        return raw - penalty

    def attach_constraints(self, constraints: Any) -> None:
        """Attach the ConstraintChecker so score() can compute soft penalties."""
        self._constraints = constraints

    def terminal_score(self, final_state: Any) -> float:
        """
        Terminal reward for total science delivered over mission.
        Large bonus proportional to accumulated delivered science value.
        """
        return final_state.payload.get("science_delivered", 0.0) * 10.0



# ---------------------------------------------------------------------------
# Greedy Baseline Objective (for comparison in validation)
# ---------------------------------------------------------------------------

class GreedyBaselineObjective(ObjectiveFunction):
    """
    Naive greedy objective: always pick the action with the shortest duration.

    Used as a baseline comparator in Monte-Carlo validation.
    Ignores energy, science value, and progress — pure time-greedy.
    """
    name = "GreedyBaseline"

    def score(self, state: Any, action: Any, next_state: Any) -> float:
        # Higher score = shorter action (greedy picks fastest)
        return -action.duration
