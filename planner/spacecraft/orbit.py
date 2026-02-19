"""
orbit.py — Simplified LEO Orbit Propagator
============================================
Implements a closed-form two-body + J2 perturbation propagator for
CubeSat-class satellites in low Earth orbit.

Physics equations
-----------------
Two-body orbital mechanics:
  r(t) = a · (cos E, sin E · √(1-e²), 0)  (perifocal frame)
  E - e·sin(E) = M(t)                       (Kepler's equation)
  M(t) = M0 + n·(t - t0)                   (mean motion)
  n = √(μ/a³)                               (mean motion [rad/s])

J2 secular drift (dominant Earth oblateness perturbation):
  dΩ/dt = -1.5 · n · J2 · (R⊕/p)² · cos(i)
  dω/dt = +0.75 · n · J2 · (R⊕/p)² · (5·cos²(i) - 1)

Coordinate transform: perifocal → ECI → ECEF → geodetic

Constants
---------
  μ = 3.986004418 × 10¹⁴ m³/s²  (Earth gravitational parameter)
  R⊕ = 6371000 m                  (Earth mean radius)
  J2 = 1.08263 × 10⁻³            (Earth J2 zonal harmonic)
  ω⊕ = 7.2921150 × 10⁻⁵ rad/s   (Earth rotation rate)

Reference: Vallado, 'Fundamentals of Astrodynamics and Applications', 4th ed.

AeroPlanX | Unified Mission Planning Framework
"""

from __future__ import annotations
import math
from dataclasses import dataclass
from typing import List, NamedTuple, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Physical Constants
# ---------------------------------------------------------------------------
MU_EARTH = 3.986004418e14   # m³/s²
R_EARTH = 6.371e6           # m
J2 = 1.08263e-3             # Earth J2 zonal harmonic
OMEGA_EARTH = 7.2921150e-5  # rad/s — Earth sidereal rotation rate
DEG = math.pi / 180.0       # Degree to radian conversion


# ---------------------------------------------------------------------------
# Orbital State Point
# ---------------------------------------------------------------------------

class OrbitPoint(NamedTuple):
    """A single point on the spacecraft ground track."""
    time: float     # Seconds from epoch
    lat: float      # Geodetic latitude [degrees]
    lon: float      # Longitude [degrees, -180..+180]
    alt_km: float   # Altitude above Earth surface [km]
    x_eci: float    # ECI X [m]
    y_eci: float    # ECI Y [m]
    z_eci: float    # ECI Z [m]


# ---------------------------------------------------------------------------
# Keplerian Element Set
# ---------------------------------------------------------------------------

@dataclass
class KeplerianElements:
    """
    Classical Keplerian orbital elements.

    Parameters
    ----------
    semi_major_axis_m : a [metres]
    eccentricity      : e [dimensionless, 0–1)
    inclination_deg   : i [degrees]
    raan_deg          : Ω — Right Ascension of Ascending Node [degrees]
    arg_perigee_deg   : ω — Argument of Perigee [degrees]
    mean_anomaly_deg  : M0 — Mean Anomaly at epoch [degrees]
    epoch_sec         : t0 — epoch time [seconds from simulation start]
    """
    semi_major_axis_m: float = 6771000.0  # ~400 km altitude
    eccentricity: float = 0.0001          # Near-circular
    inclination_deg: float = 51.6         # ISS-like inclination
    raan_deg: float = 0.0
    arg_perigee_deg: float = 0.0
    mean_anomaly_deg: float = 0.0
    epoch_sec: float = 0.0

    @property
    def semi_latus_rectum(self) -> float:
        """p = a·(1 - e²)"""
        return self.semi_major_axis_m * (1.0 - self.eccentricity ** 2)

    @property
    def mean_motion_rad_s(self) -> float:
        """n = √(μ/a³) [rad/s]"""
        return math.sqrt(MU_EARTH / self.semi_major_axis_m ** 3)

    @property
    def period_sec(self) -> float:
        """Orbital period [seconds] = 2π / n"""
        return 2.0 * math.pi / self.mean_motion_rad_s

    @property
    def altitude_km(self) -> float:
        """Approximate altitude above Earth surface [km]."""
        return (self.semi_major_axis_m - R_EARTH) / 1000.0


# ---------------------------------------------------------------------------
# Orbit Propagator
# ---------------------------------------------------------------------------

class OrbitPropagator:
    """
    Closed-form two-body + J2 secular perturbation propagator.

    Propagates a Keplerian orbit forward in time, computing ECI and
    geodetic (lat, lon, alt) at each time step.

    Parameters
    ----------
    elements : KeplerianElements — initial orbital elements at epoch
    """

    def __init__(self, elements: KeplerianElements):
        self.elem = elements
        self._n = elements.mean_motion_rad_s
        self._p = elements.semi_latus_rectum

        # Pre-compute J2 secular drift rates [rad/s]
        cos_i = math.cos(elements.inclination_deg * DEG)
        factor = -1.5 * self._n * J2 * (R_EARTH / self._p) ** 2
        self._d_raan = factor * cos_i                          # dΩ/dt
        self._d_argp = -0.5 * factor * (5.0 * cos_i ** 2 - 1.0)  # dω/dt

    @staticmethod
    def _solve_kepler(M_rad: float, e: float, tol: float = 1e-10) -> float:
        """
        Solve Kepler's equation: E - e·sin(E) = M
        using Newton-Raphson iteration.

        Parameters
        ----------
        M_rad : mean anomaly [radians]
        e     : eccentricity
        tol   : convergence tolerance

        Returns
        -------
        E_rad : eccentric anomaly [radians]
        """
        E = M_rad if e < 0.8 else math.pi  # Initial guess
        for _ in range(50):
            dE = (M_rad - E + e * math.sin(E)) / (1.0 - e * math.cos(E))
            E += dE
            if abs(dE) < tol:
                break
        return E

    def _state_at_time(self, t: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute ECI position and velocity vectors at time t [seconds from epoch].

        Returns
        -------
        r_eci : position [m] — 3-vector in ECI frame
        v_eci : velocity [m/s] — 3-vector in ECI frame
        """
        elem = self.elem
        dt = t - elem.epoch_sec

        # J2-corrected angles
        raan = math.radians(elem.raan_deg) + self._d_raan * dt
        argp = math.radians(elem.arg_perigee_deg) + self._d_argp * dt
        M = math.radians(elem.mean_anomaly_deg) + self._n * dt
        M = M % (2.0 * math.pi)

        # Eccentric anomaly (Newton-Raphson)
        E = self._solve_kepler(M, elem.eccentricity)

        # True anomaly
        sqrt_term = math.sqrt(1.0 - elem.eccentricity ** 2)
        nu = 2.0 * math.atan2(
            sqrt_term * math.sin(E),
            math.cos(E) - elem.eccentricity
        )

        # Radius in perifocal frame
        r_mag = self._p / (1.0 + elem.eccentricity * math.cos(nu))
        r_peri = np.array([r_mag * math.cos(nu), r_mag * math.sin(nu), 0.0])
        v_peri = np.array([
            -math.sqrt(MU_EARTH / self._p) * math.sin(nu),
            +math.sqrt(MU_EARTH / self._p) * (elem.eccentricity + math.cos(nu)),
            0.0
        ])

        # Rotation matrix: perifocal → ECI
        # R = R3(-Ω) · R1(-i) · R3(-ω)
        i = math.radians(elem.inclination_deg)
        R = self._perifocal_to_eci(raan, i, argp)

        r_eci = R @ r_peri
        v_eci = R @ v_peri
        return r_eci, v_eci

    @staticmethod
    def _perifocal_to_eci(raan: float, incl: float, argp: float) -> np.ndarray:
        """
        Rotation matrix from perifocal (PQW) to ECI (IJK) frame.

        R = R3(-Ω) · R1(-i) · R3(-ω)
        """
        cos_O, sin_O = math.cos(raan), math.sin(raan)
        cos_i, sin_i = math.cos(incl), math.sin(incl)
        cos_w, sin_w = math.cos(argp), math.sin(argp)

        # Elements of the combined rotation matrix
        R11 = cos_O * cos_w - sin_O * sin_w * cos_i
        R12 = -cos_O * sin_w - sin_O * cos_w * cos_i
        R13 = sin_O * sin_i

        R21 = sin_O * cos_w + cos_O * sin_w * cos_i
        R22 = -sin_O * sin_w + cos_O * cos_w * cos_i
        R23 = -cos_O * sin_i

        R31 = sin_w * sin_i
        R32 = cos_w * sin_i
        R33 = cos_i

        return np.array([[R11, R12, R13],
                         [R21, R22, R23],
                         [R31, R32, R33]])

    @staticmethod
    def _eci_to_ecef(r_eci: np.ndarray, t: float, gst0: float = 0.0) -> np.ndarray:
        """
        Rotate ECI position to ECEF using Earth sidereal rotation.

        θ_GAST(t) = θ_GAST0 + ω⊕ · t
        R_ECEF = R3(θ_GAST) · r_ECI

        Parameters
        ----------
        r_eci : ECI position [m]
        t     : time from epoch [seconds]
        gst0  : Greenwich Sidereal Time at epoch [radians]
        """
        theta = gst0 + OMEGA_EARTH * t
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        R3 = np.array([[cos_t, sin_t, 0.0],
                       [-sin_t, cos_t, 0.0],
                       [0.0,   0.0,   1.0]])
        return R3 @ r_eci

    @staticmethod
    def _ecef_to_geodetic(
        r_ecef: np.ndarray,
    ) -> Tuple[float, float, float]:
        """
        Convert ECEF Cartesian to geodetic (lat, lon, alt).

        Uses iterative Bowring method (converges in 2–3 iterations for LEO).

        Returns
        -------
        lat_deg : geodetic latitude [degrees, -90..+90]
        lon_deg : longitude [degrees, -180..+180]
        alt_km  : altitude above WGS84 ellipsoid [km]

        WGS84 constants:
          a = 6378137.0 m, f = 1/298.257223563 → b = a(1-f)
        """
        a = 6378137.0
        f = 1.0 / 298.257223563
        b = a * (1.0 - f)
        e2 = 1.0 - (b / a) ** 2         # first eccentricity squared

        x, y, z = r_ecef
        lon = math.atan2(y, x)
        p = math.sqrt(x ** 2 + y ** 2)

        # Bowring iteration
        lat = math.atan2(z, p * (1.0 - e2))
        for _ in range(5):
            sin_lat = math.sin(lat)
            N = a / math.sqrt(1.0 - e2 * sin_lat ** 2)
            lat = math.atan2(z + e2 * N * sin_lat, p)

        sin_lat = math.sin(lat)
        N = a / math.sqrt(1.0 - e2 * sin_lat ** 2)
        alt = p / math.cos(lat) - N if abs(math.cos(lat)) > 1e-10 else abs(z) / abs(sin_lat) - N * (1.0 - e2)

        return (
            math.degrees(lat),
            math.degrees(lon),
            alt / 1000.0,  # Convert m → km
        )

    def propagate(
        self,
        t_start: float,
        t_end: float,
        dt: float = 60.0,
        gst0: float = 0.0,
    ) -> List[OrbitPoint]:
        """
        Propagate the orbit from t_start to t_end with step dt.

        Parameters
        ----------
        t_start : start time [seconds from epoch]
        t_end   : end time [seconds from epoch]
        dt      : time step [seconds] (default 60 s)
        gst0    : initial Greenwich Sidereal Time [radians]

        Returns
        -------
        list of OrbitPoint — ground track and ECI state at each step
        """
        times = np.arange(t_start, t_end + dt, dt)
        track = []

        for t in times:
            r_eci, _ = self._state_at_time(t)
            r_ecef = self._eci_to_ecef(r_eci, t, gst0)
            lat, lon, alt_km = self._ecef_to_geodetic(r_ecef)
            track.append(OrbitPoint(
                time=float(t),
                lat=lat,
                lon=lon,
                alt_km=alt_km,
                x_eci=float(r_eci[0]),
                y_eci=float(r_eci[1]),
                z_eci=float(r_eci[2]),
            ))

        return track
