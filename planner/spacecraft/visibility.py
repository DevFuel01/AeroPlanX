"""
visibility.py — Ground Target and Station Visibility Windows
=============================================================
Computes when the spacecraft can see ground targets (for observation)
and ground stations (for data downlink) based on elevation angle geometry.

Visibility model
----------------
A ground point (lat, lon) is visible from the spacecraft when
the elevation angle ε above the local horizontal exceeds a minimum:

  ε = arcsin[(r_SC · r̂_tgt - R⊕) / |r_SC - r_tgt|]
  
More rigorously, using the nadir angle and Earth central angle:

  Earth central angle:  ρ = arccos(R⊕ / r_SC)
  Slant range:         d = r_SC · sin(ρ) / sin(ε + ρ)
  Elevation:           ε = arctan[(r_SC · cos(ρ) - R⊕) / d]

Simplified dot-product method used here for efficiency:
  cos(η) = (r_SC · r_tgt) / (|r_SC| · |r_tgt|)
  ε = 90° - η - arcsin(sin(η) · R⊕ / r_SC)

Windows are defined as contiguous intervals where ε ≥ ε_min.

AeroPlanX | Unified Mission Planning Framework
"""

from __future__ import annotations
import math
from typing import Dict, List, NamedTuple, Tuple

import numpy as np

from planner.spacecraft.orbit import OrbitPoint, R_EARTH, DEG


# ---------------------------------------------------------------------------
# Ground Location
# ---------------------------------------------------------------------------

class GroundLocation(NamedTuple):
    """A fixed point on Earth's surface."""
    name: str
    lat: float       # [degrees]
    lon: float       # [degrees]
    min_elevation: float = 10.0  # Minimum elevation angle [degrees] for visibility
    science_priority: float = 1.0  # Science value weight (targets only)


# ---------------------------------------------------------------------------
# Visibility Window
# ---------------------------------------------------------------------------

class VisibilityWindow(NamedTuple):
    """A contiguous interval of visibility between spacecraft and a ground point."""
    location_name: str
    t_start: float    # [seconds from epoch]
    t_end: float      # [seconds from epoch]
    max_elevation: float  # Peak elevation angle during window [degrees]
    duration: float   # = t_end - t_start [seconds]


# ---------------------------------------------------------------------------
# Visibility Computer
# ---------------------------------------------------------------------------

class VisibilityComputer:
    """
    Computes ground-target and ground-station visibility windows from
    a precomputed orbit track.

    Parameters
    ----------
    orbit_track : list of OrbitPoint — precomputed orbit ground track
    """

    def __init__(self, orbit_track: List[OrbitPoint]):
        self.track = orbit_track
        # Pre-convert ground track to ECI unit vectors for fast dot products
        self._r_sc = np.array([
            [p.x_eci, p.y_eci, p.z_eci] for p in orbit_track
        ])  # shape (N, 3)
        self._times = np.array([p.time for p in orbit_track])

    def _latlon_to_ecef(self, lat_deg: float, lon_deg: float) -> np.ndarray:
        """
        Convert geodetic lat/lon to approximate ECEF position on Earth surface.

        Uses spherical Earth approximation (acceptable for visibility angles):
          x = R⊕ · cos(lat) · cos(lon)
          y = R⊕ · cos(lat) · sin(lon)
          z = R⊕ · sin(lat)
        """
        lat = lat_deg * DEG
        lon = lon_deg * DEG
        return R_EARTH * np.array([
            math.cos(lat) * math.cos(lon),
            math.cos(lat) * math.sin(lon),
            math.sin(lat),
        ])

    def _latlon_to_eci(
        self, lat_deg: float, lon_deg: float, times: np.ndarray, gst0: float = 0.0
    ) -> np.ndarray:
        """
        Convert a fixed ground point to ECI coordinates at each orbit time step.

        Earth rotates under the satellite:
          r_ECI(t) = R3(-θ_GAST(t)) · r_ECEF

        Returns shape (N, 3).
        """
        from planner.spacecraft.orbit import OMEGA_EARTH
        r_ecef = self._latlon_to_ecef(lat_deg, lon_deg)

        N = len(times)
        r_eci = np.zeros((N, 3))
        for i, t in enumerate(times):
            theta = gst0 + OMEGA_EARTH * t
            cos_t, sin_t = math.cos(theta), math.sin(theta)
            # Inverse rotation: ECEF → ECI = R3(-theta)
            r_eci[i, 0] = cos_t * r_ecef[0] - sin_t * r_ecef[1]
            r_eci[i, 1] = sin_t * r_ecef[0] + cos_t * r_ecef[1]
            r_eci[i, 2] = r_ecef[2]  # z unchanged for rotation about z-axis
        return r_eci

    def _compute_elevation_angles(
        self, r_tgt_eci: np.ndarray
    ) -> np.ndarray:
        """
        Compute elevation angle of spacecraft above horizon at ground target,
        at each time step.

        Elevation angle ε:
          Let ρ = r_SC - r_tgt  (range vector, ECI)
          Let n̂ = r_tgt / |r_tgt|  (local vertical unit vector at target)
          ε = arcsin(n̂ · ρ̂)

        Returns array of elevation angles in degrees (shape N).
        """
        r_sc = self._r_sc                    # (N, 3) spacecraft ECI positions
        rho = r_sc - r_tgt_eci              # (N, 3) range vectors
        rho_mag = np.linalg.norm(rho, axis=1, keepdims=True)
        rho_mag = np.where(rho_mag < 1.0, 1.0, rho_mag)  # Guard zero
        rho_hat = rho / rho_mag             # (N, 3) unit range vectors

        r_tgt_mag = np.linalg.norm(r_tgt_eci, axis=1, keepdims=True)
        r_tgt_mag = np.where(r_tgt_mag < 1.0, 1.0, r_tgt_mag)
        n_hat = r_tgt_eci / r_tgt_mag       # (N, 3) local vertical unit vectors

        # dot product: n̂ · ρ̂ = sin(ε)
        sin_epsilon = np.sum(n_hat * rho_hat, axis=1)
        sin_epsilon = np.clip(sin_epsilon, -1.0, 1.0)

        return np.degrees(np.arcsin(sin_epsilon))  # (N,)

    def _extract_windows(
        self,
        location_name: str,
        elevations: np.ndarray,
        min_elevation: float,
    ) -> List[VisibilityWindow]:
        """
        Extract contiguous above-horizon intervals from an elevation time series.

        A window begins when elevation rises above min_elevation and ends when
        it drops below.

        Returns list of VisibilityWindow, possibly empty.
        """
        times = self._times
        visible = elevations >= min_elevation
        windows = []

        in_window = False
        t_start = None
        max_el = -999.0

        for i in range(len(times)):
            if visible[i] and not in_window:
                in_window = True
                t_start = times[i]
                max_el = elevations[i]
            elif visible[i] and in_window:
                max_el = max(max_el, elevations[i])
            elif not visible[i] and in_window:
                t_end = times[i - 1] if i > 0 else times[0]
                duration = t_end - t_start
                if duration >= 30.0:  # Ignore sub-30s artefacts
                    windows.append(VisibilityWindow(
                        location_name=location_name,
                        t_start=float(t_start),
                        t_end=float(t_end),
                        max_elevation=float(max_el),
                        duration=float(duration),
                    ))
                in_window = False
                max_el = -999.0

        # Close any open window at end of track
        if in_window and t_start is not None:
            t_end = float(times[-1])
            windows.append(VisibilityWindow(
                location_name=location_name,
                t_start=float(t_start),
                t_end=t_end,
                max_elevation=float(max_el),
                duration=t_end - float(t_start),
            ))

        return windows

    def compute_target_windows(
        self,
        targets: List[GroundLocation],
        gst0: float = 0.0,
    ) -> Dict[str, List[VisibilityWindow]]:
        """
        Compute observation visibility windows for all ground targets.

        Parameters
        ----------
        targets : list of GroundLocation (science targets)
        gst0    : initial Greenwich Sidereal Time [radians] at t=0

        Returns
        -------
        dict mapping target.name → list of VisibilityWindow
        """
        result = {}
        for target in targets:
            r_tgt = self._latlon_to_eci(target.lat, target.lon, self._times, gst0)
            elevations = self._compute_elevation_angles(r_tgt)
            windows = self._extract_windows(target.name, elevations, target.min_elevation)
            result[target.name] = windows
            print(f"  [Visibility] {target.name}: {len(windows)} observation windows")
        return result

    def compute_station_windows(
        self,
        stations: List[GroundLocation],
        gst0: float = 0.0,
    ) -> Dict[str, List[VisibilityWindow]]:
        """
        Compute downlink contact windows for all ground stations.

        Parameters
        ----------
        stations : list of GroundLocation (ground stations)
        gst0     : initial Greenwich Sidereal Time [radians] at t=0

        Returns
        -------
        dict mapping station.name → list of VisibilityWindow
        """
        result = {}
        for station in stations:
            r_sta = self._latlon_to_eci(station.lat, station.lon, self._times, gst0)
            elevations = self._compute_elevation_angles(r_sta)
            windows = self._extract_windows(station.name, elevations, station.min_elevation)
            result[station.name] = windows
            print(f"  [Visibility] {station.name} (GS): {len(windows)} contact windows")
        return result
