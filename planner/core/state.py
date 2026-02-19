"""
state.py — Unified Mission State Abstraction
=============================================
Defines the MissionState dataclass used by BOTH the aircraft and
spacecraft planning modules. This is the single source of truth for
the planner's world model at any point in time.

AeroPlanX | Unified Mission Planning Framework
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, Tuple


# ---------------------------------------------------------------------------
# Core State Representation
# ---------------------------------------------------------------------------

@dataclass
class MissionState:
    """
    Unified state representation for the AeroPlanX planner.

    Fields are intentionally domain-agnostic so the same Planner.solve()
    loop can drive both aircraft and spacecraft missions.

    Aircraft interpretation
    -----------------------
    position  : (x_m, y_m, alt_m)  — local ENU metres from origin
    attitude  : (heading_deg, bank_deg, pitch_deg)
    energy    : normalised fuel/battery 0.0 → 1.0

    Spacecraft interpretation
    -------------------------
    position  : (lat_deg, lon_deg, alt_km)  — geodetic
    attitude  : (pointing_mode, slew_angle_deg, 0.0)
                  pointing_mode: 0=nadir, 1=target, 2=ground-station
    energy    : normalised battery state-of-charge 0.0 → 1.0
    """

    # ------------------------------------------------------------------
    # Primary fields — always populated
    # ------------------------------------------------------------------
    position: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    """(x, y, alt) in domain-specific units (m for aircraft, deg/deg/km for SC)."""

    energy: float = 1.0
    """Normalised energy level [0, 1]. Planner enforces energy ≥ 0.05 at all times."""

    time: float = 0.0
    """Mission elapsed time in seconds."""

    attitude: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    """(primary_angle, secondary_angle, tertiary_angle) in degrees.
    Aircraft: (heading, bank, pitch).
    Spacecraft: (pointing_mode, slew_offset_deg, reserved)."""

    # ------------------------------------------------------------------
    # Domain-specific payload (arbitrary key-value extensions)
    # ------------------------------------------------------------------
    payload: Dict[str, Any] = field(default_factory=dict)
    """Extra domain-specific state. Never accessed by the core planner directly."""

    # ------------------------------------------------------------------
    # Audit / history fields
    # ------------------------------------------------------------------
    step: int = 0
    """Planning step index — incremented each time an action is applied."""

    constraint_log: list = field(default_factory=list)
    """Immutable log of (step, constraint_name, passed: bool, reason: str)."""

    def clone(self) -> "MissionState":
        """Return a deep copy of this state (safe for branching in the planner)."""
        return MissionState(
            position=tuple(self.position),
            energy=self.energy,
            time=self.time,
            attitude=tuple(self.attitude),
            payload=dict(self.payload),
            step=self.step,
            constraint_log=list(self.constraint_log),
        )

    def apply_action(self, action: Any) -> "MissionState":
        """
        Return a NEW state after applying `action`.
        Does NOT mutate self — the planner always works with immutable states.
        """
        new = self.clone()
        new.position = action.next_position(self.position)
        new.energy = max(0.0, self.energy + action.delta_energy)
        new.time = self.time + action.duration
        new.attitude = action.next_attitude(self.attitude)
        new.payload = action.update_payload(dict(self.payload))
        new.step = self.step + 1
        return new

    def __repr__(self) -> str:
        pos = tuple(round(p, 3) for p in self.position)
        return (
            f"MissionState(step={self.step}, t={self.time:.1f}s, "
            f"pos={pos}, E={self.energy:.3f}, att={self.attitude})"
        )
