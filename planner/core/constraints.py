"""
constraints.py — Unified Hard Constraint System
================================================
All mission constraints are defined here as explicit, auditable checks.
Every constraint returns (passed: bool, reason: str).

DESIGN PRINCIPLE: No constraint may silently pass. Every check must
produce a human-readable reason string for the audit log.

AeroPlanX | Unified Mission Planning Framework
"""

from __future__ import annotations
import math
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

# Forward declaration to avoid circular import
# MissionState and Action are passed as `Any` at type-check time.


# ---------------------------------------------------------------------------
# Abstract Base Constraint
# ---------------------------------------------------------------------------

class Constraint(ABC):
    """
    Base class for all hard constraints.

    Subclasses must implement `check(state, action) -> (bool, str)`.
    A return value of (False, reason) causes the planner to reject the action.

    Subclasses may also implement `margin(state, action) -> float` to enable
    soft-penalty scoring in objective functions:
      - 1.0  = far from the hard limit (no penalty needed)
      - 0.0  = exactly at the hard limit (maximum warning penalty)
      - Negative values are clamped to 0.0 by callers.
    """
    name: str = "base_constraint"
    domain: str = "both"  # "aircraft", "spacecraft", or "both"

    # Weight used by soft-penalty scoring — subclasses may override
    soft_penalty_weight: float = 1.0

    @abstractmethod
    def check(self, state: Any, action: Any) -> Tuple[bool, str]:
        """
        Evaluate the constraint BEFORE applying `action` to `state`.

        Returns
        -------
        (True, "OK")                   — constraint satisfied
        (False, "reason string")       — constraint violated; action rejected
        """

    def margin(self, state: Any, action: Any) -> float:
        """
        Return how far the (state, action) pair is from the hard limit.

        Returns a value in [0.0, 1.0]:
          1.0 → completely clear of the limit (no penalty)
          0.0 → exactly at the hard limit (maximum soft penalty)

        Default implementation: returns 1.0 (no soft penalty).
        Override in subclasses for graduated warning signals.
        """
        return 1.0

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(domain={self.domain!r})"


# ===========================================================================
# SHARED CONSTRAINTS (both domains)
# ===========================================================================

class EnergyFloorConstraint(Constraint):
    """
    Hard lower bound on energy level.

    The planner must never allow energy to drop below `floor`.
    Default 5% reserve ensures safe return / contingency power.

    Equation: E_new = E_current + action.delta_energy ≥ floor

    Soft margin: warns when projected energy is within `warn_band` of floor.
    Default warn_band = 0.15 (15% above the floor triggers graduated penalty).
    """
    name = "EnergyFloor"
    domain = "both"
    soft_penalty_weight = 2.0  # Energy is safety-critical — heavier weight

    def __init__(self, floor: float = 0.05, warn_band: float = 0.15):
        self.floor = floor
        self.warn_band = warn_band

    def check(self, state: Any, action: Any) -> Tuple[bool, str]:
        projected_energy = state.energy + action.delta_energy
        if projected_energy < self.floor:
            return (
                False,
                f"EnergyFloor violated: projected E={projected_energy:.4f} < floor={self.floor}"
            )
        return (True, "OK")

    def margin(self, state: Any, action: Any) -> float:
        """
        Margin = how far above the floor the projected energy will be,
        normalised to [0, 1] over the warn_band.
        1.0 → energy is at or above floor + warn_band (no concern)
        0.0 → energy is exactly at the hard floor
        """
        projected = state.energy + action.delta_energy
        headroom = projected - self.floor
        return max(0.0, min(1.0, headroom / self.warn_band))


class MissionTimeConstraint(Constraint):
    """
    Hard upper bound on total mission time.

    Equation: t_current ≤ max_time  (evaluated at action START time)

    Design note: We evaluate at the START of the action, not the end.
    The planner's terminal_condition function handles mission end correctly;
    the final action may extend slightly past max_time which is acceptable
    since it allows clean termination without false-positive violations.

    An action is rejected only if it starts AFTER the time limit has already
    been reached (i.e., the planner should have stopped earlier).

    Soft margin: warns when elapsed time is within `warn_band_sec` of limit.
    Default warn_band_sec = 300 s (5 minutes of warning before the hard cap).
    """
    name = "MissionTime"
    domain = "both"
    soft_penalty_weight = 1.0

    def __init__(self, max_time_sec: float, warn_band_sec: float = 300.0):
        self.max_time_sec = max_time_sec
        self.warn_band_sec = warn_band_sec

    def check(self, state: Any, action: Any) -> Tuple[bool, str]:
        # Reject actions that START after the mission time limit
        if state.time > self.max_time_sec:
            return (
                False,
                f"MissionTime: action starts at t={state.time:.1f}s > limit={self.max_time_sec}s"
            )
        return (True, "OK")

    def margin(self, state: Any, action: Any) -> float:
        """
        Margin = how much time remains before the hard cap,
        normalised over warn_band_sec.
        1.0 → plenty of time left
        0.0 → elapsed time is at or beyond the limit
        """
        time_left = self.max_time_sec - state.time
        return max(0.0, min(1.0, time_left / self.warn_band_sec))


# ===========================================================================
# AIRCRAFT CONSTRAINTS
# ===========================================================================

class ClimbRateConstraint(Constraint):
    """
    Enforce maximum climb and descent rate for the aircraft.

    Computed from the altitude change over the action segment:
      climb_rate = |Δalt| / duration  [m/s]

    Equation: |Δalt| / duration ≤ max_climb_rate_ms

    Default: 5.0 m/s (~1000 ft/min) — typical for a 5 kg fixed-wing UAV.
    Applies equally to climb and descent.

    Soft margin: warns when vertical rate is within `warn_frac` of the limit.
    """
    name = "ClimbRate"
    domain = "aircraft"
    soft_penalty_weight = 0.7

    def __init__(
        self,
        max_climb_rate_ms: float = 5.0,
        warn_frac: float = 0.30,
    ):
        self.max_rate = max_climb_rate_ms
        self.warn_band = self.max_rate * warn_frac

    def check(self, state: Any, action: Any) -> Tuple[bool, str]:
        if not hasattr(action, "_target_position"):
            return (True, "OK")  # Not a maneuver action

        current_alt = state.position[2]
        target_alt = action._target_position[2]
        dz = abs(target_alt - current_alt)
        duration = max(action.duration, 0.1)
        climb_rate = dz / duration

        if climb_rate > self.max_rate:
            return (
                False,
                f"ClimbRate: {climb_rate:.2f} m/s > limit={self.max_rate} m/s "
                f"(Δalt={target_alt - current_alt:+.1f} m, dt={duration:.1f}s)"
            )
        return (True, "OK")

    def margin(self, state: Any, action: Any) -> float:
        """
        Margin = how far below the climb rate limit we are,
        normalised over warn_band.
        1.0 → well within limit
        0.0 → exactly at the limit
        """
        if not hasattr(action, "_target_position"):
            return 1.0

        current_alt = state.position[2]
        target_alt = action._target_position[2]
        dz = abs(target_alt - current_alt)
        duration = max(action.duration, 0.1)
        climb_rate = dz / duration

        headroom = self.max_rate - climb_rate
        return max(0.0, min(1.0, headroom / self.warn_band))

class GeofenceConstraint(Constraint):
    """
    Enforce that the aircraft remains inside a polygon geofence.

    Uses the ray-casting algorithm for point-in-polygon testing.
    Both the current position and the action target must be inside.

    Parameters
    ----------
    polygon : list of (x, y) vertices in metres (ENU frame)
    """
    name = "GeofencePolygon"
    domain = "aircraft"

    def __init__(self, polygon: List[Tuple[float, float]]):
        self.polygon = polygon

    def _point_in_polygon(self, x: float, y: float) -> bool:
        """Ray-casting algorithm. O(n) per call."""
        n = len(self.polygon)
        inside = False
        j = n - 1
        for i in range(n):
            xi, yi = self.polygon[i]
            xj, yj = self.polygon[j]
            if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi):
                inside = not inside
            j = i
        return inside

    def check(self, state: Any, action: Any) -> Tuple[bool, str]:
        # Check current position
        cx, cy, _ = state.position
        if not self._point_in_polygon(cx, cy):
            return (False, f"GeofencePolygon: current pos ({cx:.1f},{cy:.1f}) outside fence")

        # Check target position (for maneuver actions)
        if hasattr(action, "_target_position"):
            tx, ty, _ = action._target_position
            if not self._point_in_polygon(tx, ty):
                return (False, f"GeofencePolygon: target ({tx:.1f},{ty:.1f}) outside fence")

        return (True, "OK")


class AltitudeBandConstraint(Constraint):
    """
    Enforce minimum and maximum altitude for the aircraft.

    Equation: alt_min ≤ alt ≤ alt_max
    """
    name = "AltitudeBand"
    domain = "aircraft"

    def __init__(self, alt_min_m: float = 50.0, alt_max_m: float = 3000.0):
        self.alt_min = alt_min_m
        self.alt_max = alt_max_m

    def check(self, state: Any, action: Any) -> Tuple[bool, str]:
        # Check target altitude for maneuver actions
        if hasattr(action, "_target_position"):
            _, _, alt = action._target_position
        else:
            _, _, alt = state.position

        if alt < self.alt_min:
            return (False, f"AltitudeBand: alt={alt:.1f}m < min={self.alt_min}m")
        if alt > self.alt_max:
            return (False, f"AltitudeBand: alt={alt:.1f}m > max={self.alt_max}m")
        return (True, "OK")


class MaxBankAngleConstraint(Constraint):
    """
    Enforce maximum bank angle for coordinated turn.

    Equation: |φ| ≤ φ_max
    Default: 30° — structural and control limit for most UAVs.

    Soft margin: warns when bank angle is within `warn_band_deg` of max.
    """
    name = "MaxBankAngle"
    domain = "aircraft"
    soft_penalty_weight = 0.8

    def __init__(self, max_bank_deg: float = 30.0, warn_band_deg: float = 8.0):
        self.max_bank_deg = max_bank_deg
        self.warn_band_deg = warn_band_deg

    def check(self, state: Any, action: Any) -> Tuple[bool, str]:
        bank = getattr(action, "_bank_angle", 0.0)
        if abs(bank) > self.max_bank_deg:
            return (
                False,
                f"MaxBankAngle: |φ|={abs(bank):.1f}° > limit={self.max_bank_deg}°"
            )
        return (True, "OK")

    def margin(self, state: Any, action: Any) -> float:
        """
        Margin = how far the bank angle is below the hard limit,
        normalised over warn_band_deg.
        1.0 → bank is comfortably within limits
        0.0 → bank is exactly at the hard limit
        """
        bank = abs(getattr(action, "_bank_angle", 0.0))
        headroom = self.max_bank_deg - bank
        return max(0.0, min(1.0, headroom / self.warn_band_deg))


class MaxTurnRateConstraint(Constraint):
    """
    Enforce maximum turn rate for structural integrity.

    For a coordinated turn:  ω = g·tan(φ) / V
    Rearranged:  φ = atan(ω·V / g)

    We check the implied bank angle from the heading change and
    verify it is within limits.

    Equation: ω = |Δheading| / duration ≤ ω_max

    Soft margin: warns when turn rate is within `warn_frac` of the limit.
    """
    name = "MaxTurnRate"
    domain = "aircraft"
    soft_penalty_weight = 0.6

    def __init__(self, max_turn_rate_deg_per_sec: float = 3.0, warn_frac: float = 0.25):
        self.max_rate = max_turn_rate_deg_per_sec
        # Warn when within this fraction of the limit (e.g. 0.25 → warn at 75% of max)
        self.warn_band = self.max_rate * warn_frac

    def _heading_to(self, from_pos: Tuple, to_pos: Tuple) -> float:
        """Compute bearing from from_pos to to_pos in degrees [0, 360)."""
        dx = to_pos[0] - from_pos[0]
        dy = to_pos[1] - from_pos[1]
        return math.degrees(math.atan2(dy, dx)) % 360.0

    def check(self, state: Any, action: Any) -> Tuple[bool, str]:
        if not hasattr(action, "_target_position"):
            return (True, "OK")  # Not a maneuver action

        current_heading = state.attitude[0]
        new_heading = self._heading_to(state.position, action._target_position)

        # Shortest angular difference
        delta = (new_heading - current_heading + 180.0) % 360.0 - 180.0

        duration = max(action.duration, 0.1)
        turn_rate = abs(delta) / duration

        if turn_rate > self.max_rate:
            return (
                False,
                f"MaxTurnRate: ω={turn_rate:.2f}°/s > limit={self.max_rate}°/s "
                f"(Δhdg={delta:.1f}°, dt={duration:.1f}s)"
            )
        return (True, "OK")

    def margin(self, state: Any, action: Any) -> float:
        """
        Margin = how far below the turn rate limit we are,
        normalised over warn_band.
        1.0 → well within limit
        0.0 → exactly at the limit
        """
        if not hasattr(action, "_target_position"):
            return 1.0

        current_heading = state.attitude[0]
        new_heading = self._heading_to(state.position, action._target_position)
        delta = (new_heading - current_heading + 180.0) % 360.0 - 180.0
        duration = max(action.duration, 0.1)
        turn_rate = abs(delta) / duration

        headroom = self.max_rate - turn_rate
        return max(0.0, min(1.0, headroom / self.warn_band))


# ===========================================================================
# SPACECRAFT CONSTRAINTS
# ===========================================================================

class VisibilityWindowConstraint(Constraint):
    """
    Ensure an ObserveAction only executes within a precomputed visibility window.

    Parameters
    ----------
    windows : dict mapping target_id → list of (t_start, t_end) tuples
    """
    name = "VisibilityWindow"
    domain = "spacecraft"

    def __init__(self, windows: Dict[str, List[Tuple[float, float]]]):
        self.windows = windows  # {target_id: [(t_start, t_end), ...]}

    def check(self, state: Any, action: Any) -> Tuple[bool, str]:
        from planner.core.action import ObserveAction
        if not isinstance(action, ObserveAction):
            return (True, "OK")

        tid = action.target_id
        t = state.time
        t_end = t + action.duration

        target_windows = self.windows.get(tid, [])
        for (ws, we) in target_windows:
            if ws <= t and t_end <= we:
                return (True, "OK")

        return (
            False,
            f"VisibilityWindow: target {tid!r} not visible at t=[{t:.0f},{t_end:.0f}]s"
        )


class ContactWindowConstraint(Constraint):
    """
    Ensure a DownlinkAction only executes during a ground station contact window.

    Parameters
    ----------
    windows : dict mapping station_id → list of (t_start, t_end) tuples
    """
    name = "ContactWindow"
    domain = "spacecraft"

    def __init__(self, windows: Dict[str, List[Tuple[float, float]]]):
        self.windows = windows  # {station_id: [(t_start, t_end), ...]}

    def check(self, state: Any, action: Any) -> Tuple[bool, str]:
        from planner.core.action import DownlinkAction
        if not isinstance(action, DownlinkAction):
            return (True, "OK")

        sid = action.station_id
        t = state.time
        t_end = t + action.duration

        station_windows = self.windows.get(sid, [])
        for (ws, we) in station_windows:
            if ws <= t and t_end <= we:
                return (True, "OK")

        return (
            False,
            f"ContactWindow: station {sid!r} not reachable at t=[{t:.0f},{t_end:.0f}]s"
        )


class SlewFeasibilityConstraint(Constraint):
    """
    Ensure attitude slew from current to target is achievable within action duration.

    Equation: |Δpointing| ≤ slew_rate [deg/s] × duration [s]
    Default slew rate: 1 deg/s (typical small CubeSat reaction wheel capability).
    """
    name = "SlewFeasibility"
    domain = "spacecraft"

    def __init__(self, max_slew_rate_deg_per_sec: float = 1.0):
        self.max_slew_rate = max_slew_rate_deg_per_sec

    def check(self, state: Any, action: Any) -> Tuple[bool, str]:
        from planner.core.action import ObserveAction, DownlinkAction
        if not isinstance(action, (ObserveAction, DownlinkAction)):
            return (True, "OK")

        slew_angle = getattr(action, "_slew_angle", 0.0)
        duration = max(action.duration, 0.1)
        required_rate = abs(slew_angle) / duration

        if required_rate > self.max_slew_rate:
            return (
                False,
                f"SlewFeasibility: need {required_rate:.2f}°/s > limit={self.max_slew_rate}°/s"
            )
        return (True, "OK")


class PowerDutyCycleConstraint(Constraint):
    """
    Limit the fraction of time the payload is active per orbit.

    Thermal and power budget constraint — payload (imager/comms) cannot
    operate more than `max_duty_cycle` fraction of each orbit period.

    Tracked via payload["active_time_in_orbit"] and ["orbit_period"].

    Equation: T_active / T_orbit ≤ max_duty_cycle
    Default: 40% duty cycle.

    Soft margin: warns when duty cycle is within `warn_band` of the limit.
    Default warn_band = 0.10 (10% below max triggers graduated penalty).
    """
    name = "PowerDutyCycle"
    domain = "spacecraft"
    soft_penalty_weight = 1.2

    def __init__(self, max_duty_cycle: float = 0.40, warn_band: float = 0.10):
        self.max_duty_cycle = max_duty_cycle
        self.warn_band = warn_band

    def check(self, state: Any, action: Any) -> Tuple[bool, str]:
        from planner.core.action import ObserveAction, DownlinkAction, IdleAction
        if isinstance(action, IdleAction):
            return (True, "OK")

        orbit_period = state.payload.get("orbit_period", 5700.0)  # ~95 min LEO default
        active_time = state.payload.get("active_time_in_orbit", 0.0)
        projected_active = active_time + action.duration
        duty = projected_active / orbit_period

        if duty > self.max_duty_cycle:
            return (
                False,
                f"PowerDutyCycle: duty={duty:.2%} > limit={self.max_duty_cycle:.0%}"
            )
        return (True, "OK")

    def margin(self, state: Any, action: Any) -> float:
        """
        Margin = how far below the duty cycle limit we are,
        normalised over warn_band.
        1.0 → well within limit
        0.0 → exactly at the limit
        """
        from planner.core.action import IdleAction
        if isinstance(action, IdleAction):
            return 1.0

        orbit_period = state.payload.get("orbit_period", 5700.0)
        active_time = state.payload.get("active_time_in_orbit", 0.0)
        projected_active = active_time + action.duration
        duty = projected_active / orbit_period

        headroom = self.max_duty_cycle - duty
        return max(0.0, min(1.0, headroom / self.warn_band))


# ===========================================================================
# Constraint Checker — Aggregator
# ===========================================================================

class ConstraintChecker:
    """
    Runs all registered constraints against (state, action) and
    returns a full audit result.

    Usage
    -----
    checker = ConstraintChecker([EnergyFloorConstraint(), GeofenceConstraint(poly)])
    passed, violations, log = checker.check_all(state, action)
    penalty = checker.soft_penalty_total(state, action)
    """

    def __init__(self, constraints: List[Constraint]):
        self.constraints = constraints

    def check_all(
        self, state: Any, action: Any
    ) -> Tuple[bool, List[str], List[Tuple[str, bool, str]]]:
        """
        Evaluate all constraints.

        Returns
        -------
        overall_passed : bool  — True only if ALL constraints pass
        violations     : list of violation reason strings
        audit_log      : list of (constraint_name, passed, reason)
        """
        overall_passed = True
        violations: List[str] = []
        audit_log: List[Tuple[str, bool, str]] = []

        for c in self.constraints:
            passed, reason = c.check(state, action)
            audit_log.append((c.name, passed, reason))
            if not passed:
                overall_passed = False
                violations.append(f"[{c.name}] {reason}")

        return overall_passed, violations, audit_log

    def soft_penalty_total(self, state: Any, action: Any) -> float:
        """
        Compute the total soft penalty for a feasible (state, action) pair.

        For each constraint that implements margin(), a penalty is computed as:

            penalty_i = weight_i × (1 − margin_i)

        where margin_i ∈ [0, 1]:
          - margin = 1.0 → far from the limit → zero penalty
          - margin = 0.0 → at the hard limit → full penalty = weight

        The penalty grows continuously as the action approaches any limit,
        giving the objective function a smooth gradient to steer away from
        constraint boundaries without ever violating them.

        Returns
        -------
        float — total soft penalty (≥ 0). Subtract from objective score.
        """
        total = 0.0
        for c in self.constraints:
            m = c.margin(state, action)
            # Only apply penalty when within the warning zone (margin < 1.0)
            if m < 1.0:
                total += c.soft_penalty_weight * (1.0 - m)
        return total

    def add(self, constraint: Constraint) -> None:
        """Add a constraint to the checker."""
        self.constraints.append(constraint)

    def count_violations_in_log(
        self, log: List[Tuple[str, bool, str]]
    ) -> Dict[str, int]:
        """Summarise violations by constraint name from an audit log."""
        counts: Dict[str, int] = {}
        for name, passed, _ in log:
            if not passed:
                counts[name] = counts.get(name, 0) + 1
        return counts
