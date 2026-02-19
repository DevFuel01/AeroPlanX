"""
wind.py — Time-Varying Spatial Wind Model
==========================================
Provides a seeded, deterministic wind field for aircraft mission simulation.
Implements the Dryden turbulence model for realistic atmospheric disturbances,
superimposed on a mean spatial wind field.

Physics background
------------------
The Dryden model is a standard turbulence model (MIL-HDBK-1797) that
approximates atmospheric turbulence as a stationary Gaussian random process
filtered through a rational transfer function. Here we use a discrete-time
approximation for computational efficiency.

Wind components:
  u(x, y, t) = U_mean(x, y) + u_turbulence(t)
  v(x, y, t) = V_mean(x, y) + v_turbulence(t)

Mean field: sinusoidal spatial variation (representative of orographic effects)
  U_mean = U0 · sin(kx · x) · cos(kt · t)
  V_mean = V0 · cos(ky · y) · sin(kt · t)

Dryden turbulence (low-altitude, MIL-HDBK-1797):
  σ_u = 1.5 m/s, L_u = 200 m  (longitudinal scale)
  σ_v = 1.5 m/s, L_v = 200 m  (lateral scale)

AeroPlanX | Unified Mission Planning Framework
"""

from __future__ import annotations
import math
import numpy as np
from typing import Tuple


# ---------------------------------------------------------------------------
# Wind Model
# ---------------------------------------------------------------------------

class WindModel:
    """
    Seeded, deterministic spatial + temporal wind field for UAV simulation.

    All random draws are via a seeded numpy RNG — given the same seed,
    the output is perfectly reproducible.

    Parameters
    ----------
    base_speed_ms  : mean wind speed magnitude [m/s]
    base_direction : mean wind direction [degrees from North, clockwise]
    turbulence_intensity : σ multiplier for Dryden turbulence [0–1]
    seed           : integer RNG seed for full reproducibility
    spatial_scale  : spatial variation wavelength [metres]
    dt             : time step for turbulence integration [seconds]
    """

    # Dryden model constants (MIL-HDBK-1797 low-altitude light turbulence)
    _SIGMA_U = 1.5          # m/s — longitudinal turbulence intensity
    _SIGMA_V = 1.5          # m/s — lateral turbulence intensity
    _L_U = 200.0            # m   — longitudinal scale length
    _L_V = 200.0            # m   — lateral scale length

    def __init__(
        self,
        base_speed_ms: float = 8.0,
        base_direction_deg: float = 270.0,  # Westerly (from West)
        turbulence_intensity: float = 0.3,
        seed: int = 42,
        spatial_scale: float = 5000.0,
        dt: float = 10.0,
    ):
        self.base_speed = base_speed_ms
        self.base_dir_rad = math.radians(base_direction_deg)
        self.turbulence_intensity = turbulence_intensity
        self.seed = seed
        self.spatial_scale = spatial_scale
        self.dt = dt

        # Pre-generate turbulence time series for a 24-hour window
        # Using Dryden shaping filter: discrete AR(1) approximation
        self._rng = np.random.default_rng(seed)
        self._turbulence_u, self._turbulence_v = self._generate_dryden_turbulence()

        # Cache the base wind components
        self._U0 = base_speed_ms * math.cos(self.base_dir_rad)
        self._V0 = base_speed_ms * math.sin(self.base_dir_rad)

    def _generate_dryden_turbulence(
        self, duration_sec: float = 86400.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate Dryden turbulence time series using a discrete AR(1) filter.

        The Dryden PSD for longitudinal turbulence at low altitude:
          Φ_u(ω) = σ_u² · (2L_u/π) / (1 + (L_u·ω/V)²)

        Discretised as a first-order autoregressive filter:
          u[k] = a · u[k-1] + b · w[k]

        where w is white Gaussian noise, and the AR coefficients are derived
        from the Dryden correlation time τ = L_u / V_airspeed.

        Reference: MIL-HDBK-1797, Section 20.4
        """
        airspeed_ref = 20.0  # m/s — reference airspeed for filter design

        # Correlation times
        tau_u = self._L_U / airspeed_ref  # seconds
        tau_v = self._L_V / airspeed_ref

        # AR(1) filter coefficients
        a_u = math.exp(-self.dt / tau_u)
        a_v = math.exp(-self.dt / tau_v)
        b_u = self.turbulence_intensity * self._SIGMA_U * math.sqrt(1 - a_u ** 2)
        b_v = self.turbulence_intensity * self._SIGMA_V * math.sqrt(1 - a_v ** 2)

        N = int(duration_sec / self.dt) + 100

        # Generate white noise inputs
        w_u = self._rng.standard_normal(N)
        w_v = self._rng.standard_normal(N)

        # Apply AR(1) filter
        u_turb = np.zeros(N)
        v_turb = np.zeros(N)
        for i in range(1, N):
            u_turb[i] = a_u * u_turb[i - 1] + b_u * w_u[i]
            v_turb[i] = a_v * v_turb[i - 1] + b_v * w_v[i]

        return u_turb, v_turb

    def get_wind(
        self, x: float, y: float, t: float
    ) -> Tuple[float, float]:
        """
        Return wind vector (u, v) [m/s] at position (x, y) [m] and time t [s].

        u : East component [m/s]
        v : North component [m/s]

        Mean field uses sinusoidal spatial variation:
          U_mean(x, y, t) = U0 · [1 + 0.3·sin(2π·x/λ)] · [1 + 0.2·cos(2π·t/T_day)]
          V_mean(x, y, t) = V0 · [1 + 0.3·cos(2π·y/λ)] · [1 + 0.2·sin(2π·t/T_day)]
        """
        T_day = 86400.0
        lam = self.spatial_scale

        # Spatial + diurnal modulation of mean field
        spatial_u = 1.0 + 0.3 * math.sin(2 * math.pi * x / lam)
        temporal_u = 1.0 + 0.2 * math.cos(2 * math.pi * t / T_day)
        u_mean = self._U0 * spatial_u * temporal_u

        spatial_v = 1.0 + 0.3 * math.cos(2 * math.pi * y / lam)
        temporal_v = 1.0 + 0.2 * math.sin(2 * math.pi * t / T_day)
        v_mean = self._V0 * spatial_v * temporal_v

        # Dryden turbulence (time-indexed)
        idx = min(int(t / self.dt), len(self._turbulence_u) - 1)
        u_turb = self._turbulence_u[idx]
        v_turb = self._turbulence_v[idx]

        return (u_mean + u_turb, v_mean + v_turb)

    def get_speed_direction(
        self, x: float, y: float, t: float
    ) -> Tuple[float, float]:
        """Return wind speed [m/s] and direction [degrees from North]."""
        u, v = self.get_wind(x, y, t)
        speed = math.sqrt(u ** 2 + v ** 2)
        direction = math.degrees(math.atan2(u, v)) % 360.0
        return speed, direction
