"""
run.py — AeroPlanX Unified Mission Planning Framework
======================================================
Single-command entry point. Run with:

    python run.py  (from project root: c:\\xampp\\htdocs\\AeroPlanX)

Execution sequence
------------------
1. Loads mission config from config/mission_config.json
2. Aircraft mission planning + trajectory plots
3. Spacecraft 7-day mission planning + timeline plots
4. Monte-Carlo wind robustness validation (N=50 runs)
5. Aggregate metrics report + /outputs/summary.json

All outputs are saved to /outputs/
All constraint violations are logged and counted.
The final summary.json is consumed by the frontend dashboard.

AeroPlanX | Unified Mission Planning Framework
"""

import sys
import os
import json
import time as wallclock

# ---------------------------------------------------------------------------
# Path setup — ensure project root is on sys.path when run from any directory
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

CONFIG_PATH = os.path.join(PROJECT_ROOT, "config", "mission_config.json")

BANNER = """
╔══════════════════════════════════════════════════════════════╗
║   AeroPlanX — Unified Mission Planning & Simulation Engine   ║
║   Aircraft (UAV) + Spacecraft (CubeSat LEO)                  ║
║   Single command | Full validation | Zero violations         ║
╚══════════════════════════════════════════════════════════════╝
"""


def load_mission_config(path: str) -> dict:
    """Load mission configuration from JSON."""
    if not os.path.exists(path):
        print(f"Warning: Config not found at {path}. Using defaults.")
        return {}
    try:
        with open(path, "r") as f:
            print(f"Loading configuration from {path}...")
            return json.load(f)
    except Exception as e:
        print(f"Error loading config: {e}")
        return {}


def run_aircraft_mission(config: dict, output_dir: str = OUTPUT_DIR) -> dict:
    """Execute the aircraft mission and return metrics."""
    from planner.aircraft.mission import AircraftMission
    
    # Parse aircraft config
    ac_cfg = config.get("aircraft", {})
    waypoints = ac_cfg.get("waypoints")  # List of [x,y,z]
    geofence = ac_cfg.get("geofence")    # List of [x,y]
    
    # Convert lists to tuples if needed, though Mission accepts lists
    
    mission = AircraftMission(
        waypoints=waypoints,
        geofence=geofence,
        wind_seed=42,
        output_dir=output_dir,
        verbose=True,
    )
    plan, metrics = mission.run(save_plots=True)
    return plan, metrics


def run_spacecraft_mission(config: dict, output_dir: str = OUTPUT_DIR) -> dict:
    """Execute the 7-day spacecraft mission and return metrics."""
    from planner.spacecraft.mission import SpacecraftMission
    from planner.spacecraft.orbit import KeplerianElements
    from planner.spacecraft.visibility import GroundLocation
    
    sc_cfg = config.get("spacecraft", {})
    
    # Parse elements
    elem_dict = sc_cfg.get("elements")
    elements = KeplerianElements(**elem_dict) if elem_dict else None
    
    # Parse targets
    targets_data = sc_cfg.get("targets")
    targets = []
    if targets_data:
        for t in targets_data:
            targets.append(GroundLocation(
                name=t["name"], lat=t["lat"], lon=t["lon"], 
                min_elevation=t.get("min_el", 10.0),
                science_priority=t.get("priority", 1.0)
            ))
            
    # Parse stations
    stations_data = sc_cfg.get("stations")
    stations = []
    if stations_data:
        for s in stations_data:
            stations.append(GroundLocation(
                name=s["name"], lat=s["lat"], lon=s["lon"],
                min_elevation=s.get("min_el", 5.0)
            ))
            
    # Duration (not directly passed to Init but handled globally in mission.py)
    # Ideally should pass it, but changing constant is harder.
    # We'll use the default 7 days for now unless we update mission.py constant.

    mission = SpacecraftMission(
        elements=elements,
        targets=targets if targets else None,
        stations=stations if stations else None,
        output_dir=output_dir,
        verbose=True,
    )
    plan, metrics = mission.run(save_plots=True)
    return plan, metrics


def run_validation(config: dict, output_dir: str = OUTPUT_DIR) -> tuple:
    """Run Monte-Carlo validation for both domains and return aggregate results."""
    from planner.validation.monte_carlo import run_monte_carlo, run_spacecraft_mc
    
    mc_cfg = config.get("monte_carlo", {})
    n_ac = mc_cfg.get("n_runs_aircraft", 50)
    n_sc = mc_cfg.get("n_runs_spacecraft", 20)
    
    # Aircraft MC
    ac_results = run_monte_carlo(
        n_runs=n_ac,
        output_dir=output_dir,
        verbose=False,
    )
    
    # Spacecraft MC
    sc_results = run_spacecraft_mc(
        n_runs=n_sc,
        output_dir=output_dir,
        verbose=False,
    )
    
    return ac_results, sc_results


def print_final_report(
    ac_metrics: dict, sc_metrics: dict, 
    ac_mc_results: dict, sc_mc_results: dict
) -> None:
    """Print the final engineering summary to console."""
    total_violations = (
        ac_metrics.get("constraint_violations", 0)
        + sc_metrics.get("constraint_violations", 0)
        + ac_mc_results.get("total_constraint_violations", 0)
        + sc_mc_results.get("total_constraint_violations", 0)
    )

    print("\n" + "=" * 62)
    print("  AEROPLAX FINAL VALIDATION REPORT")
    print("=" * 62)

    print("\n  ── AIRCRAFT MISSION ──────────────────────────────────")
    print(f"  Mission Time        : {ac_metrics.get('total_time_min', 0):.1f} min")
    print(f"  Waypoints Visited   : {ac_metrics.get('waypoints_visited', 0)}"
          f"/{ac_metrics.get('waypoints_total', 0)}")
    print(f"  Energy Used         : {ac_metrics.get('energy_used_pct', 0):.1f}%")
    print(f"  Constraint Violations: {ac_metrics.get('constraint_violations', 0)}")

    print("\n  ── SPACECRAFT 7-DAY MISSION ───────────────────────────")
    print(f"  Mission Duration    : {sc_metrics.get('mission_duration_days', 0):.2f} days")
    print(f"  Orbits Completed    : {sc_metrics.get('orbits_completed', 0):.1f}")
    print(f"  Observations Done   : {sc_metrics.get('observations_executed', 0)}")
    print(f"  Downlinks Done      : {sc_metrics.get('downlinks_executed', 0)}")
    print(f"  Science Collected   : {sc_metrics.get('science_collected', 0):.1f} AU")
    print(f"  Science Delivered   : {sc_metrics.get('science_delivered', 0):.1f} AU")
    print(f"  Delivery Efficiency : {sc_metrics.get('delivery_efficiency_pct', 0):.1f}%")
    print(f"  Constraint Violations: {sc_metrics.get('constraint_violations', 0)}")

    print("\n  ── AIRCRAFT MONTE-CARLO ──────────────────────────────")
    print(f"  Runs                : {ac_mc_results.get('n_runs', 0)}")
    print(f"  Planner Success Rate: {ac_mc_results.get('success_rate', 0)*100:.1f}%")
    print(f"  Greedy Success Rate : {ac_mc_results.get('greedy_success_rate', 0)*100:.1f}%")
    print(f"  Total Violations    : {ac_mc_results.get('total_constraint_violations', 0)}")

    print("\n  ── SPACECRAFT MONTE-CARLO ─────────────────────────────")
    print(f"  Runs                : {sc_mc_results.get('n_runs', 0)}")
    print(f"  Planner Success Rate: {sc_mc_results.get('success_rate', 0)*100:.1f}%")
    print(f"  Mean Science        : {sc_mc_results.get('science_delivered', {}).get('mean', 0):.1f}")
    print(f"  Total Violations    : {sc_mc_results.get('total_constraint_violations', 0)}")

    print("\n" + "=" * 62)
    print(f"  TOTAL CONSTRAINT VIOLATIONS: {total_violations}")
    verdict = "  ✓ VALIDATION PASSED" if total_violations == 0 else "  ✗ VALIDATION FAILED"
    print(f"  {verdict}")
    print("=" * 62)


def main():
    """Main execution entry point."""
    import argparse
    parser = argparse.ArgumentParser(description="AeroPlanX Mission Runner")
    parser.add_argument("--run-id", type=str, help="Unique Run ID (for history tracking)", default=None)
    parser.add_argument("--output-dir", type=str, help="Custom output directory", default=None)
    args = parser.parse_args()

    # Determine output directory
    if args.output_dir:
        out_dir = args.output_dir
    elif args.run_id:
        out_dir = os.path.join(OUTPUT_DIR, f"run_{args.run_id}")
    else:
        out_dir = OUTPUT_DIR

    os.makedirs(out_dir, exist_ok=True)
    print(BANNER)
    print(f"  Run ID: {args.run_id or 'latest'}")
    print(f"  Output Dir: {out_dir}")

    t_total = wallclock.time()
    
    # Load config
    config = load_mission_config(CONFIG_PATH)

    # ── Step 1: Aircraft Mission ──────────────────────────────────
    print("\n[Step 1/3] Aircraft Mission Planning...")
    t0 = wallclock.time()
    # Pass output_dir to mission classes if possible
    # But mission classes use 'output_dir' arg in initialization
    # We need to update run_aircraft_mission to accept output_dir
    ac_plan, ac_metrics = run_aircraft_mission(config, output_dir=out_dir)
    print(f"  Completed in {wallclock.time()-t0:.1f}s")

    # ── Step 2: Spacecraft Mission ────────────────────────────────
    print("\n[Step 2/3] Spacecraft 7-Day Mission Planning...")
    t0 = wallclock.time()
    sc_plan, sc_metrics = run_spacecraft_mission(config, output_dir=out_dir)
    print(f"  Completed in {wallclock.time()-t0:.1f}s")

    # ── Step 3: Monte-Carlo Validation ────────────────────────────
    print(f"\n[Step 3/3] Monte-Carlo Validation...")
    t0 = wallclock.time()
    ac_mc_results, sc_mc_results = run_validation(config, output_dir=out_dir)
    print(f"  Completed in {wallclock.time()-t0:.1f}s")

    # ── Save summary ──────────────────────────────────────────────
    from planner.validation.metrics import save_summary
    combined_mc = {
        "n_runs": ac_mc_results["n_runs"] + sc_mc_results["n_runs"],
        "success_rate": (ac_mc_results.get("success_rate", 0) + sc_mc_results.get("success_rate", 0)) / 2,
        "greedy_success_rate": ac_mc_results.get("greedy_success_rate", 0),
        "total_constraint_violations": ac_mc_results["total_constraint_violations"] + sc_mc_results["total_constraint_violations"],
    }
    save_summary(ac_metrics, sc_metrics, combined_mc, output_dir=out_dir)

    # ── Final report ──────────────────────────────────────────────
    print_final_report(ac_metrics, sc_metrics, ac_mc_results, sc_mc_results)

    total_wall = wallclock.time() - t_total
    print(f"\n  Total wall-clock time: {total_wall:.1f}s ({total_wall/60:.1f} min)")
    print(f"  All outputs saved to: {out_dir}")
    
    # ── Store in Database (if run_id provided) ─────────────────────
    if args.run_id:
        print("\n  Storing results in database...")
        php_script = os.path.join(PROJECT_ROOT, "backend", "cli_store.php")
        store_cmd = f"php \"{php_script}\" \"{args.run_id}\" \"{out_dir}\""
        if os.system(store_cmd) != 0:
            print("  Warning: Failed to store results in DB.")
        else:
            print("  Results stored successfully.")
    
    print()

    # Exit code: 0 = success, 1 = violations detected
    total_violations = (
        ac_metrics.get("constraint_violations", 0)
        + sc_metrics.get("constraint_violations", 0)
        + ac_mc_results.get("total_constraint_violations", 0)
        + sc_mc_results.get("total_constraint_violations", 0)
    )
    sys.exit(0 if total_violations == 0 else 1)


if __name__ == "__main__":
    main()
