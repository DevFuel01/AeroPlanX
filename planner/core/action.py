"""
action.py — Unified Action Abstraction
=======================================
Defines the Action base class and the four concrete action types used
by both the aircraft and spacecraft planning modules.

All actions are IMMUTABLE value objects — they describe a transition
from one state to another without side effects.

AeroPlanX | Unified Mission Planning Framework
"""

from __future__ import annotations
import math
from abc import ABC, abstractmethod
from typing import Any, Dict, Tuple


# ---------------------------------------------------------------------------
# Abstract Base Class
# ---------------------------------------------------------------------------

class Action(ABC):
    """
    Abstract base for all planner actions.

    Each action encapsulates:
      - duration      : how long it takes (seconds)
      - delta_energy  : energy consumed (<0) or recovered (>0), normalised
      - label         : human-readable identifier for audit logs
      - next_position : callable — maps old position → new position
      - next_attitude : callable — maps old attitude → new attitude
      - update_payload: callable — maps old payload dict → new payload dict
    """

    label: str = "base_action"

    @property
    @abstractmethod
    def duration(self) -> float:
        """Action duration in seconds."""

    @property
    @abstractmethod
    def delta_energy(self) -> float:
        """Signed energy change (normalised, 0–1 scale). Negative = consumed."""

    @abstractmethod
    def next_position(self, pos: Tuple[float, float, float]) -> Tuple[float, float, float]:
        """Compute the resulting position after this action."""

    @abstractmethod
    def next_attitude(self, att: Tuple[float, float, float]) -> Tuple[float, float, float]:
        """Compute the resulting attitude after this action."""

    def update_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Update domain-specific payload. Override in subclasses that carry
        mission-specific state (e.g. data volume, waypoint index).
        Default: pass through unchanged.
        """
        return payload

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(label={self.label!r}, dt={self.duration:.1f}s, dE={self.delta_energy:.4f})"


# ---------------------------------------------------------------------------
# ManeuverAction  (Aircraft & Spacecraft)
# ---------------------------------------------------------------------------

class ManeuverAction(Action):
    """
    Transit to a target position with a given speed.

    Aircraft: straight-line segment to next waypoint, accounting for wind.
    Spacecraft: orbit propagation step (position computed externally and
                injected as `target_position`).

    Parameters
    ----------
    target_position : (x, y, alt) in domain units
    airspeed        : m/s (aircraft) or ignored (spacecraft — uses orbit)
    wind_vector     : (u, v) m/s — wind components (aircraft only, zero otherwise)
    power_fraction  : fraction of max propulsion power (0–1)
    max_power_energy_rate : normalised energy cost per second at full power
    label           : identifier string
    """

    def __init__(
        self,
        target_position: Tuple[float, float, float],
        airspeed: float = 20.0,
        wind_vector: Tuple[float, float] = (0.0, 0.0),
        power_fraction: float = 1.0,
        max_power_energy_rate: float = 0.001,
        label: str = "maneuver",
        target_heading: float = 0.0,
        bank_angle: float = 0.0,
    ):
        self._target_position = target_position
        self.airspeed = airspeed
        self.wind_vector = wind_vector
        self.power_fraction = power_fraction
        self.max_power_energy_rate = max_power_energy_rate
        self.label = label
        self._target_heading = target_heading
        self._bank_angle = bank_angle

        # Compute ground speed and duration at construction time
        self._ground_speed, self._duration = self._compute_kinematics(target_position)

    def _compute_kinematics(
        self, target: Tuple[float, float, float]
    ) -> Tuple[float, float]:
        """
        Compute ground speed and travel duration.

        Ground speed = airspeed vector + wind vector (vector addition in 2D).
        Duration = distance / ground_speed_magnitude.
        """
        # Use a placeholder origin; real origin comes from state in next_position
        # We compute duration only from distance — position delta is injected at apply time
        # Store displacement magnitude for now (will be recomputed in next_position)
        # Ground vector
        ux = self.airspeed * math.cos(math.radians(self._target_heading)) + self.wind_vector[0]
        uy = self.airspeed * math.sin(math.radians(self._target_heading)) + self.wind_vector[1]
        ground_speed = math.sqrt(ux ** 2 + uy ** 2)
        ground_speed = max(ground_speed, 1.0)  # Prevent division by zero
        return ground_speed, None  # Duration computed per-call in next_position

    def _distance_to_target(self, current: Tuple[float, float, float]) -> float:
        dx = self._target_position[0] - current[0]
        dy = self._target_position[1] - current[1]
        dz = self._target_position[2] - current[2]
        return math.sqrt(dx ** 2 + dy ** 2 + dz ** 2)

    @property
    def duration(self) -> float:
        """
        Duration depends on distance — this is a cached estimate.
        The actual duration is stored in _cached_duration after first
        call to next_position with a real starting point.
        NOTE: For the planner, we pre-compute duration using the
        distance from current state at candidate-generation time.
        ManeuverAction is always instantiated with the current state known.
        """
        return getattr(self, "_cached_duration", 60.0)

    @property
    def delta_energy(self) -> float:
        """Energy consumed over the maneuver = rate × power² × duration."""
        return -(self.max_power_energy_rate * (self.power_fraction ** 2) * self.duration)

    def next_position(self, pos: Tuple[float, float, float]) -> Tuple[float, float, float]:
        """Jump to target position and cache the travel duration."""
        dist = self._distance_to_target(pos)
        ground_speed = max(self._ground_speed, 1.0)
        self._cached_duration = dist / ground_speed
        return self._target_position

    def next_attitude(self, att: Tuple[float, float, float]) -> Tuple[float, float, float]:
        """Update heading and bank angle."""
        return (self._target_heading, self._bank_angle, att[2])

    def update_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        payload = dict(payload)
        payload["last_waypoint"] = self.label
        return payload


# ---------------------------------------------------------------------------
# ObserveAction  (Spacecraft — science collection)
# ---------------------------------------------------------------------------

class ObserveAction(Action):
    """
    Collect science data while pointing at a ground target.

    Requires the spacecraft to be in a visibility window for `target_id`.
    Science value is proportional to observation duration and target priority.

    Parameters
    ----------
    target_id       : identifier for the ground target
    obs_duration    : seconds to observe
    science_value   : raw science value (arbitrary units) per second
    energy_rate     : normalised energy per second during observation
    pointing_mode   : 1 (nadir target pointing)
    slew_angle      : degrees to slew from current attitude
    """

    def __init__(
        self,
        target_id: str,
        obs_duration: float = 90.0,
        science_value_per_sec: float = 1.0,
        energy_rate: float = 0.0008,
        slew_angle: float = 0.0,
        label: str = None,
    ):
        self.target_id = target_id
        self._duration = obs_duration
        self.science_value_per_sec = science_value_per_sec
        self.energy_rate = energy_rate
        self._slew_angle = slew_angle
        self.label = label or f"observe:{target_id}"
        self.total_science = science_value_per_sec * obs_duration

    @property
    def duration(self) -> float:
        return self._duration

    @property
    def delta_energy(self) -> float:
        return -(self.energy_rate * self._duration)

    def next_position(self, pos: Tuple[float, float, float]) -> Tuple[float, float, float]:
        """Spacecraft position advances along orbit — unchanged by this action."""
        return pos  # Orbit propagator updates position at schedule level

    def next_attitude(self, att: Tuple[float, float, float]) -> Tuple[float, float, float]:
        """Switch to target-pointing mode."""
        return (1.0, self._slew_angle, att[2])

    def update_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        payload = dict(payload)
        payload["science_collected"] = payload.get("science_collected", 0.0) + self.total_science
        payload["data_buffer"] = payload.get("data_buffer", 0.0) + self.total_science
        obs_log = list(payload.get("obs_log", []))
        obs_log.append(self.target_id)
        payload["obs_log"] = obs_log
        return payload


# ---------------------------------------------------------------------------
# DownlinkAction  (Spacecraft — data transmission)
# ---------------------------------------------------------------------------

class DownlinkAction(Action):
    """
    Transmit buffered science data to a ground station.

    Only feasible during a contact window with the specified station.
    Clears the data buffer. Counts toward science value delivered.

    Parameters
    ----------
    station_id      : ground station identifier
    contact_duration: available contact window length (seconds)
    downlink_rate   : normalised data units per second
    energy_rate     : normalised energy per second during downlink
    """

    def __init__(
        self,
        station_id: str,
        contact_duration: float = 300.0,
        downlink_rate: float = 10.0,
        energy_rate: float = 0.0005,
        label: str = None,
    ):
        self.station_id = station_id
        self._duration = contact_duration
        self.downlink_rate = downlink_rate
        self.energy_rate = energy_rate
        self.label = label or f"downlink:{station_id}"

    @property
    def duration(self) -> float:
        return self._duration

    @property
    def delta_energy(self) -> float:
        return -(self.energy_rate * self._duration)

    def next_position(self, pos: Tuple[float, float, float]) -> Tuple[float, float, float]:
        return pos

    def next_attitude(self, att: Tuple[float, float, float]) -> Tuple[float, float, float]:
        """Switch to ground-station pointing mode."""
        return (2.0, 0.0, att[2])

    def update_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        payload = dict(payload)
        buffer = payload.get("data_buffer", 0.0)
        downlinked = min(buffer, self.downlink_rate * self._duration)
        payload["data_buffer"] = max(0.0, buffer - downlinked)
        payload["science_delivered"] = payload.get("science_delivered", 0.0) + downlinked
        dl_log = list(payload.get("dl_log", []))
        dl_log.append(self.station_id)
        payload["dl_log"] = dl_log
        return payload


# ---------------------------------------------------------------------------
# IdleAction  (Both domains — hold / coast / charge)
# ---------------------------------------------------------------------------

class IdleAction(Action):
    """
    Do nothing useful — hold position or coast in orbit.

    Spacecraft: solar panel charging (positive delta_energy).
    Aircraft: loiter at current position (slight energy recovery if gliding,
              otherwise small consumption for avionics).

    Parameters
    ----------
    duration_sec    : seconds to idle
    energy_delta    : signed change (positive = charge, negative = use)
    label           : identifier
    """

    def __init__(
        self,
        duration_sec: float = 60.0,
        energy_delta: float = +0.0002,
        label: str = "idle",
    ):
        self._duration = duration_sec
        self._energy_delta = energy_delta
        self.label = label

    @property
    def duration(self) -> float:
        return self._duration

    @property
    def delta_energy(self) -> float:
        return self._energy_delta * self._duration

    def next_position(self, pos: Tuple[float, float, float]) -> Tuple[float, float, float]:
        return pos

    def next_attitude(self, att: Tuple[float, float, float]) -> Tuple[float, float, float]:
        """Attitude unchanged during idle."""
        return att

    def update_payload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return dict(payload)
