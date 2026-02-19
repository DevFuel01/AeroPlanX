"""
route_optimizer.py — Automatic Route Generation & Ordering
===========================================================
Provides simple but effective route ordering algorithms for the aircraft
mission planner. Given an unordered set of waypoints, these algorithms
return an ordered sequence that minimises total path length (a proxy for
time and energy) without requiring the full planner to run first.

Algorithms implemented
----------------------
1. Nearest-Neighbour (NN) Greedy   — O(n²) — default, fast, good quality
2. Two-Opt Local Search            — O(n²) per pass — optional refinement
   Applied after NN to remove crossing segments (standard TSP improvement).

Usage
-----
from planner.aircraft.route_optimizer import order_waypoints

ordered = order_waypoints(waypoints, start_index=0, algorithm="nn+2opt")

AeroPlanX | Unified Mission Planning Framework
"""

from __future__ import annotations
import math
from typing import List, Optional, Tuple


# ---------------------------------------------------------------------------
# Distance helpers
# ---------------------------------------------------------------------------

def _dist2d(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    """2-D Euclidean distance between two (x, y, alt) waypoints [metres]."""
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def _dist3d(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
    """3-D Euclidean distance between two (x, y, alt) waypoints [metres]."""
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _path_length(
    waypoints: List[Tuple[float, float, float]],
    use_3d: bool = False,
) -> float:
    """Total path length for an ordered waypoint list."""
    dist_fn = _dist3d if use_3d else _dist2d
    return sum(dist_fn(waypoints[i], waypoints[i + 1]) for i in range(len(waypoints) - 1))


# ---------------------------------------------------------------------------
# Nearest-Neighbour Greedy Algorithm
# ---------------------------------------------------------------------------

def _nearest_neighbour(
    waypoints: List[Tuple[float, float, float]],
    start_idx: int = 0,
    use_3d: bool = False,
) -> List[int]:
    """
    Nearest-neighbour greedy ordering.

    Starting from `start_idx`, repeatedly visit the closest unvisited
    waypoint. Returns the ordered list of indices (start_idx always first).

    Time complexity: O(n²)
    Quality:        3–25% above optimal for typical cases
    """
    dist_fn = _dist3d if use_3d else _dist2d
    n = len(waypoints)
    unvisited = set(range(n))
    tour: List[int] = []

    current = start_idx
    unvisited.discard(current)
    tour.append(current)

    while unvisited:
        nearest = min(unvisited, key=lambda j: dist_fn(waypoints[current], waypoints[j]))
        tour.append(nearest)
        unvisited.discard(nearest)
        current = nearest

    return tour


# ---------------------------------------------------------------------------
# 2-Opt Local Search Refinement
# ---------------------------------------------------------------------------

def _two_opt(
    waypoints: List[Tuple[float, float, float]],
    tour: List[int],
    use_3d: bool = False,
    max_passes: int = 50,
) -> List[int]:
    """
    2-opt local search improvement on an existing tour.

    For every pair of edges (i, k), checks whether reversing the segment
    between them shortens the total path. Repeats until no improvement is
    found or `max_passes` is reached.

    Time complexity: O(n²) per pass
    Improvement:    Typically 5–15% over nearest-neighbour alone

    The first and last waypoints are FIXED (not swapped) so that the
    mission always departs from and returns to the intended positions.
    """
    dist_fn = _dist3d if use_3d else _dist2d
    n = len(tour)
    best = tour[:]

    for _ in range(max_passes):
        improved = False
        for i in range(1, n - 2):
            for k in range(i + 1, n - 1):
                # Current edge lengths
                d_before = (
                    dist_fn(waypoints[best[i - 1]], waypoints[best[i]])
                    + dist_fn(waypoints[best[k]], waypoints[best[k + 1]])
                )
                # Proposed reversed-segment edge lengths
                d_after = (
                    dist_fn(waypoints[best[i - 1]], waypoints[best[k]])
                    + dist_fn(waypoints[best[i]], waypoints[best[k + 1]])
                )
                if d_after < d_before - 1e-6:
                    # Reverse the sub-segment [i..k]
                    best[i : k + 1] = best[i : k + 1][::-1]
                    improved = True
        if not improved:
            break

    return best


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def order_waypoints(
    waypoints: List[Tuple[float, float, float]],
    start_index: int = 0,
    end_index: Optional[int] = None,
    algorithm: str = "nn+2opt",
    use_3d: bool = False,
) -> List[Tuple[float, float, float]]:
    """
    Return an ordered copy of `waypoints` that minimises total path length.

    Parameters
    ----------
    waypoints    : list of (x, y, alt) tuples [metres ENU]
    start_index  : index of the mandatory first waypoint (e.g. takeoff/home)
    end_index    : optional index of the mandatory last waypoint (e.g. return-to-home).
                   If provided, that waypoint is pinned to the end of the tour
                   and not included in the intermediate ordering.
    algorithm    : one of:
                   "nn"       — nearest-neighbour greedy only
                   "nn+2opt"  — nearest-neighbour + 2-opt refinement (default)
    use_3d       : if True, distances include altitude differences

    Returns
    -------
    List of waypoints in optimised visit order.
    """
    if len(waypoints) <= 2:
        return list(waypoints)  # Nothing to reorder

    # Separate fixed endpoints from the free waypoints
    fixed_start = waypoints[start_index]
    free_indices = [i for i in range(len(waypoints)) if i != start_index]
    fixed_end = None

    if end_index is not None and end_index != start_index:
        fixed_end = waypoints[end_index]
        free_indices = [i for i in free_indices if i != end_index]

    # Build a sub-list of free waypoints (those that can be reordered)
    free_wps = [waypoints[i] for i in free_indices]

    if not free_wps:
        result = [fixed_start]
        if fixed_end is not None:
            result.append(fixed_end)
        return result

    # Run nearest-neighbour on the free waypoints from the start position
    # We prepend the fixed_start as a virtual node to anchor the NN
    combined = [fixed_start] + free_wps
    nn_tour = _nearest_neighbour(combined, start_idx=0, use_3d=use_3d)

    if algorithm == "nn+2opt":
        nn_tour = _two_opt(combined, nn_tour, use_3d=use_3d)

    # Reconstruct ordered list (skip index 0 = fixed_start, already prepended)
    ordered = [combined[i] for i in nn_tour]

    # Ensure fixed_start is first (should already be, but enforce)
    if ordered[0] != fixed_start:
        if fixed_start in ordered:
            ordered.remove(fixed_start)
        ordered.insert(0, fixed_start)

    # Append fixed_end if specified
    if fixed_end is not None:
        if fixed_end in ordered:
            ordered.remove(fixed_end)
        ordered.append(fixed_end)

    original_len = (
        _path_length(waypoints, use_3d)
        if not use_3d
        else _path_length(waypoints, use_3d=True)
    )
    optimised_len = _path_length(ordered, use_3d)
    improvement = max(0.0, (original_len - optimised_len) / original_len * 100) if original_len > 0 else 0.0

    print(
        f"  [RouteOptimizer] {algorithm.upper()} | "
        f"{len(waypoints)} waypoints | "
        f"Original path: {original_len/1000:.2f} km → "
        f"Optimised: {optimised_len/1000:.2f} km | "
        f"Improvement: {improvement:.1f}%"
    )

    return ordered
