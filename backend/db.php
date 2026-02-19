<?php
/**
 * db.php — AeroPlanX Database Connection and Schema
 * ===================================================
 * MySQL connection for XAMPP environment.
 * Creates all required tables on first call to init_db().
 *
 * Run from XAMPP at http://localhost/AeroPlanX/backend/
 *
 * AeroPlanX | Unified Mission Planning Framework
 */

define('DB_HOST', 'localhost');
define('DB_USER', 'root');
define('DB_PASS', '');
define('DB_NAME', 'aeroplax');

/**
 * Get a PDO database connection.
 * Creates the database if it does not exist.
 */
function get_db(): PDO {
    // First connect without database to create it if needed
    $dsn_init = "mysql:host=" . DB_HOST . ";charset=utf8mb4";
    $options = [
        PDO::ATTR_ERRMODE            => PDO::ERRMODE_EXCEPTION,
        PDO::ATTR_DEFAULT_FETCH_MODE => PDO::FETCH_ASSOC,
    ];

    $pdo_init = new PDO($dsn_init, DB_USER, DB_PASS, $options);
    $pdo_init->exec("CREATE DATABASE IF NOT EXISTS `" . DB_NAME . "` CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci");

    // Connect to the specific database
    $dsn = "mysql:host=" . DB_HOST . ";dbname=" . DB_NAME . ";charset=utf8mb4";
    $pdo = new PDO($dsn, DB_USER, DB_PASS, $options);
    return $pdo;
}

/**
 * Initialise all required tables.
 * Safe to call multiple times (uses CREATE TABLE IF NOT EXISTS).
 */
function init_db(): void {
    $pdo = get_db();

    // missions — top-level mission run records
    $pdo->exec("
        CREATE TABLE IF NOT EXISTS missions (
            id          INT AUTO_INCREMENT PRIMARY KEY,
            domain      ENUM('aircraft','spacecraft','both') NOT NULL,
            run_at      DATETIME DEFAULT CURRENT_TIMESTAMP,
            wind_seed   INT DEFAULT NULL,
            duration_sec FLOAT DEFAULT NULL,
            total_violations INT DEFAULT 0,
            valid       TINYINT(1) DEFAULT 1,
            metadata    JSON DEFAULT NULL
        ) ENGINE=InnoDB
    ");

    // trajectories — aircraft waypoint-by-waypoint trajectory
    $pdo->exec("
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
        ) ENGINE=InnoDB
    ");

    // schedules — spacecraft time-ordered action schedule
    $pdo->exec("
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
        ) ENGINE=InnoDB
    ");

    // metrics — key-value metric storage per mission
    $pdo->exec("
        CREATE TABLE IF NOT EXISTS metrics (
            id          INT AUTO_INCREMENT PRIMARY KEY,
            mission_id  INT NOT NULL,
            metric_name VARCHAR(64) NOT NULL,
            metric_value TEXT NOT NULL,
            FOREIGN KEY (mission_id) REFERENCES missions(id) ON DELETE CASCADE
        ) ENGINE=InnoDB
    ");

    // monte_carlo_runs — individual MC run results
    $pdo->exec("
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
        ) ENGINE=InnoDB
    ");
}
