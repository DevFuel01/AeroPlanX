"""
model.py — Aircraft Dynamics and Energy Model
=============================================
Implements the kinematic and energetic model for a fixed-wing UAV.

Physics equations used
----------------------
1. Coordinated Turn:  ω = g·tan(φ) / V    [rad/s]
   Bank angle limit:  |φ| ≤ 30°
   Turn rate limit:   ω ≤ 3°/s

2. Ground speed:      V_ground = V_airspeed_vec + V_wind_vec
   V_airspeed_vec = V_a · (cos θ, sin θ)  where θ = track bearing

3. Energy model:
   P_total = P_avionics + P_propulsion
   P_avionics = constant (sensors, flight computer) = 50 W
   P_propulsion = C_p · (thrust)² ≈ C_p · (drag penalty from wind)²
   E_normalised ∈ [0, 1] — 1.0 = full battery
   E_rate = P_total / E_capacity  where E_capacity = 1000 Wh (assumed)

4. Endurance estimate:
   t_endurance = E_0 · E_capacity / P_total_cruise

Model parameters
----------------
Based on a representative 5 kg fixed-wing UAV (e.g., PX4 mapper class):
  Wingspan: 1.5 m, MTOW: 5 kg, Cruise speed: 18–22 m/s
  Cruise power: ~150 W total, Endurance: ~4 hr @ 150 W

AeroPlanX | Unified Mission Planning Framework
"""

from __future__ import annotations
import math
from typing import Tuple


# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------
G = 9.81  # m/s² — standard gravity


# ---------------------------------------------------------------------------
# Aircraft Model
# ---------------------------------------------------------------------------

class AircraftModel:
    """
    Fixed-wing UAV kinematic and energy model.

    Parameters
    ----------
    cruise_speed_ms     : nominal airspeed [m/s]
    max_bank_angle_deg  : structural bank angle limit [degrees]
    max_turn_rate_dps   : maximum turn rate [degrees/second]
    power_avionics_w    : constant avionics power draw [Watts]
    power_cruise_w      : propulsion power at cruise [Watts]
    energy_capacity_wh  : total battery capacity [Watt-hours]
    alt_cruise_m        : nominal cruise altitude [metres AGL]
    """

    def __init__(
        self,
        cruise_speed_ms: float = 20.0,
        max_bank_angle_deg: float = 30.0,
        max_turn_rate_dps: float = 3.0,
        power_avionics_w: float = 50.0,
        power_cruise_w: float = 150.0,
        energy_capacity_wh: float = 1000.0,
        alt_cruise_m: float = 300.0,
    ):
        self.cruise_speed = cruise_speed_ms
        self.max_bank_deg = max_bank_angle_deg
        self.max_turn_rate_dps = max_turn_rate_dps
        self.power_avionics = power_avionics_w
        self.power_cruise = power_cruise_w
        self.energy_capacity = energy_capacity_wh * 3600.0  # Convert to Joules
        self.alt_cruise = alt_cruise_m

        # Derived: normalised energy rate at cruise [1/s]
        self._energy_rate_cruise = (power_avionics_w + power_cruise_w) / self.energy_capacity

    @property
    def max_endurance_sec(self) -> float:
        """Theoretical endurance at cruise power [seconds]."""
        return self.energy_capacity / (self.power_avionics + self.power_cruise)

    def ground_speed_vector(
        self, heading_deg: float, wind_u: float, wind_v: float
    ) -> Tuple[float, float]:
        """
        Compute ground speed vector.

        V_ground = V_airspeed + V_wind
        V_airspeed = V_a · (cos(heading), sin(heading))  — East-North components

        Parameters
        ----------
        heading_deg : aircraft heading [degrees from East, CCW]
        wind_u      : East wind component [m/s]
        wind_v      : North wind component [m/s]

        Returns
        -------
        (vg_x, vg_y) — ground velocity components [m/s]
        """
        heading_rad = math.radians(heading_deg)
        va_x = self.cruise_speed * math.cos(heading_rad)
        va_y = self.cruise_speed * math.sin(heading_rad)
        return (va_x + wind_u, va_y + wind_v)

    def ground_speed_magnitude(
        self, heading_deg: float, wind_u: float, wind_v: float
    ) -> float:
        """Return scalar ground speed [m/s]."""
        vx, vy = self.ground_speed_vector(heading_deg, wind_u, wind_v)
        return math.sqrt(vx ** 2 + vy ** 2)

    def energy_rate(self, power_fraction: float = 1.0) -> float:
        """
        Normalised energy consumption rate [1/s] at given power fraction.

        P_total = P_avionics + P_propulsion · power_fraction²
        (Quadratic throttle-to-power approximation)
        """
        p_prop = self.power_cruise * (power_fraction ** 2)
        p_total = self.power_avionics + p_prop
        return p_total / self.energy_capacity

    def required_bank_for_turn_rate(self, turn_rate_dps: float) -> float:
        """
        Compute required bank angle for a given turn rate.

        Coordinated turn equation:  ω = g·tan(φ) / V
        → φ = atan(ω·V / g)

        Parameters
        ----------
        turn_rate_dps : desired turn rate [degrees/second]

        Returns
        -------
        bank_angle_deg : required bank angle [degrees]
        """
        omega_rads = math.radians(turn_rate_dps)
        tan_phi = omega_rads * self.cruise_speed / G
        return math.degrees(math.atan(tan_phi))

    def compute_heading_to(
        self, from_pos: Tuple[float, float, float], to_pos: Tuple[float, float, float]
    ) -> float:
        """
        Compute heading angle to fly from from_pos to to_pos.

        Returns heading in degrees from East (mathematical convention),
        suitable for use in ground_speed_vector().
        """
        dx = to_pos[0] - from_pos[0]
        dy = to_pos[1] - from_pos[1]
        return math.degrees(math.atan2(dy, dx))

    def compute_bank_angle(
        self,
        current_heading_deg: float,
        target_heading_deg: float,
        segment_duration_sec: float,
    ) -> float:
        """
        Compute the bank angle required for a heading change over a segment.

        Uses the shortest angular path (±180°).

        Returns bank_angle_deg [clamped to max_bank_deg].
        """
        delta = (target_heading_deg - current_heading_deg + 180.0) % 360.0 - 180.0
        if segment_duration_sec < 0.1:
            turn_rate = self.max_turn_rate_dps
        else:
            turn_rate = min(abs(delta) / segment_duration_sec, self.max_turn_rate_dps)

        bank = self.required_bank_for_turn_rate(turn_rate)
        return min(bank, self.max_bank_deg) * (1 if delta >= 0 else -1)

    def compute_segment_duration(
        self,
        from_pos: Tuple[float, float, float],
        to_pos: Tuple[float, float, float],
        wind_u: float,
        wind_v: float,
    ) -> float:
        """
        Compute time to fly from from_pos to to_pos including wind effect.

        Returns duration in seconds.
        """
        dx = to_pos[0] - from_pos[0]
        dy = to_pos[1] - from_pos[1]
        dz = to_pos[2] - from_pos[2]
        dist = math.sqrt(dx ** 2 + dy ** 2 + dz ** 2)

        heading = self.compute_heading_to(from_pos, to_pos)
        gs = self.ground_speed_magnitude(heading, wind_u, wind_v)
        gs = max(gs, 1.0)  # Prevent division by zero in severe headwinds

        return dist / gs
