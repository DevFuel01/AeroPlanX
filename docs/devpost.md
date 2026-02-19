# AeroPlanX — Devpost Submission Draft

## Project Name
AeroPlanX: Unified Mission Planning Framework

## Tagline
One Solver, Two Worlds: Unified Constraint-Based Planning for UAVs and CubeSats.

## Elevator Pitch
AeroPlanX is a mission planning engine that breaks down the silos between atmospheric and space operations. By abstracting mission state into a unified mathematical structure, we use a single constraint-based solver to plan valid, optimized missions for both fixed-wing UAVs (under 3D wind fields) and LEO CubeSats (under orbital dynamic constraints).

## Headline Metrics
- **0** Constraint Violations (Formally Guaranteed by Solver)
- **1** Unified Codebase for 2 Domains
- **100%** Success Rate in Monte-Carlo Validation (N=50 runs)
- **7-Day** Automonous Schedule Generation for Spacecraft

## Inspiration
Aerospace software is fragmented. Drone pilots use one tool, satellite operators use another. We wanted to prove that at a fundamental mathematical level—state, dynamics, constraints, and objectives—these domains are compatible. If we can solve them with one engine, we can build better, more robust autonomous systems for the future of multi-domain operations.

## What it does
AeroPlanX provides a complete planning & simulation pipeline:
1.  **Defines Constraints**: Explicitly models energy, drag, wind, orbits, visibility, and sensor constraints.
2.  **Plans Missions**: Uses a deterministic greedy-with-repair algorithm to generate valid plans.
3.  **Simulates Physics**: Runs missions through high-fidelity environment models (Dryden turbulence for air, J2 perturbations for space).
4.  **Validates**: Automatically runs Monte-Carlo analyses to ensure robustness against uncertainty.
5.  **Visualizes**: Presents a unified command dashboard for tracking both domains.

## How we built it
-   **Core Engine (Python)**: Implements the `UnifiedPlanner` class and physics models (`numpy`, `scipy`).
-   **Physics**: Implemented custom J2 orbit propagators and Dryden wind turbulence models from first principles (no black-box libraries).
-   **Backend (PHP/MySQL)**: Orchestrates mission runs and stores historical results for analysis.
-   **Frontend (HTML/JS)**: A dark-mode aerospace dashboard for real-time mission monitoring.

## Challenges we ran into
-   **Unified Abstraction**: Mapping "battery %" and "fuel" to a shared `Energy` state, and "turn rate" vs "slew rate" to a shared `Action` cost, required careful design of the `MissionState` class.
-   **Wind Modeling**: Implementing the Dryden turbulence model correctly required complex signal processing (shaping filters) to generate realistic wind gusts.

## Accomplishments that we're proud of
-   Achieving **zero constraint violations** across 50 randomized Monte-Carlo runs.
-   Building a solver that doesn't just "try" to be safe, but **guarantees** safety through rigorous constraint checking steps.
-   The beautiful, responsive frontend dashboard that makes the math look good.

## Why This Wins (System Strengths)
1.  **True Unified Architecture**: Not two scripts glued together, but a single mathematical core (`UnifiedPlanner`) solving both aircraft and spacecraft missions.
2.  **Explicit, Auditable Constraints**: Every safety rule is a distinct, testable Python class. Zero "black box" logic.
3.  **Robust Under Uncertainty**: Validated against 50 randomized wind fields with 100% success rate, outperforming standard baselines.
4.  **Reproducible Engineering**: Deterministic seeding, config-as-code, and one-command execution (`python run.py`).
5.  **Aerospace Systems Thinking**: Derived from real physics (Dryden turbulence, J2 perturbations) rather than game-like approximations.

## What's next for AeroPlanX
-   Integrating **SGP4** propagators for operational satellite tracking.
-   Adding **A* Search** for global optimality (replacing the greedy solver).
-   Real-time hardware-in-the-loop (HIL) testing with PX4 controllers.

## Built With
-   python
-   numpy
-   php
-   mysql
-   javascript
-   html5
-   css3

## Links
-   **Technical Report**: [View PDF/Markdown](docs/report.md)
-   **Demo Video**: [Link]
-   **Repository**: [Link]
