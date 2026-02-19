-- AeroPlanX Schema
-- =================
-- Can be imported via phpMyAdmin or `mysql -u root < database/schema.sql`

CREATE DATABASE IF NOT EXISTS `aeroplax` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE `aeroplax`;

-- Missions: top-level run records
CREATE TABLE IF NOT EXISTS missions (
    id          INT AUTO_INCREMENT PRIMARY KEY,
    domain      ENUM('aircraft','spacecraft','both') NOT NULL,
    run_at      DATETIME DEFAULT CURRENT_TIMESTAMP,
    wind_seed   INT DEFAULT NULL,
    duration_sec FLOAT DEFAULT NULL,
    total_violations INT DEFAULT 0,
    valid       TINYINT(1) DEFAULT 1,
    metadata    JSON DEFAULT NULL
) ENGINE=InnoDB;

-- Trajectories: Aircraft waypoint-by-waypoint trajectory
CREATE TABLE IF NOT EXISTS trajectories (
    id          INT AUTO_INCREMENT PRIMARY KEY,
    mission_id  INT NOT NULL,
    step        INT NOT NULL,
    time_sec    FLOAT NOT NULL,
    x_m         FLOAT NOT NULL,
    y_m         FLOAT NOT NULL,
    alt_m       FLOAT NOT NULL,
    energy      FLOAT NOT NULL,
    action_label VARCHAR(64) DEFAULT NULL,
    FOREIGN KEY (mission_id) REFERENCES missions(id) ON DELETE CASCADE
) ENGINE=InnoDB;

-- Schedules: Spacecraft time-ordered action schedule
CREATE TABLE IF NOT EXISTS schedules (
    id          INT AUTO_INCREMENT PRIMARY KEY,
    mission_id  INT NOT NULL,
    step        INT NOT NULL,
    t_start_sec FLOAT NOT NULL,
    t_end_sec   FLOAT NOT NULL,
    action_type ENUM('observe','downlink','idle','maneuver') NOT NULL,
    target      VARCHAR(64) DEFAULT NULL,
    science_val FLOAT DEFAULT NULL,
    energy_after FLOAT DEFAULT NULL,
    FOREIGN KEY (mission_id) REFERENCES missions(id) ON DELETE CASCADE
) ENGINE=InnoDB;

-- Metrics: Key-value metric storage per mission
CREATE TABLE IF NOT EXISTS metrics (
    id          INT AUTO_INCREMENT PRIMARY KEY,
    mission_id  INT NOT NULL,
    metric_name VARCHAR(64) NOT NULL,
    metric_value TEXT NOT NULL,
    FOREIGN KEY (mission_id) REFERENCES missions(id) ON DELETE CASCADE
) ENGINE=InnoDB;

-- Monte Carlo Runs: Individual MC iteration results
CREATE TABLE IF NOT EXISTS monte_carlo_runs (
    id          INT AUTO_INCREMENT PRIMARY KEY,
    batch_id    INT NOT NULL,
    seed        INT NOT NULL,
    success     TINYINT(1) NOT NULL,
    total_time_sec FLOAT NOT NULL,
    final_energy   FLOAT NOT NULL,
    waypoints_visited INT NOT NULL,
    violations  INT NOT NULL DEFAULT 0,
    planner_type ENUM('unified','greedy') NOT NULL
) ENGINE=InnoDB;
