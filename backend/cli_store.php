<?php

/**
 * cli_store.php — CLI Script to Store Mission Results
 * =====================================================
 * Executed by Python run.py after mission completion.
 * Ingests summary.json and stores it in the MySQL database.
 *
 * Usage:
 *   php cli_store.php <run_id> <output_dir>
 */

require_once __DIR__ . '/db.php';

if ($argc < 3) {
    echo "Usage: php cli_store.php <run_id> <output_dir>\n";
    exit(1);
}

$run_id = $argv[1];
$output_dir = $argv[2];
$summary_path = $output_dir . '/summary.json';

if (!file_exists($summary_path)) {
    echo "Error: summary.json not found in $output_dir\n";
    exit(1);
}

$json_content = file_get_contents($summary_path);
$data = json_decode($json_content, true);

if (!$data) {
    echo "Error: Invalid JSON in summary.json\n";
    exit(1);
}

// Extract key fields for tabular columns
$domain = 'both'; // Unified planner runs both
$wind_seed = $data['aircraft']['wind_seed'] ?? null;
$violations = $data['total_constraint_violations'] ?? 0;
$valid = ($violations === 0) ? 1 : 0;

// Calculate total duration (wallclock or mission time?)
// Let's use the sum of mission times as a proxy for complexity,
// or just 0 if not tracked.
// summary.json doesn't track wallclock execution time of the run itself in the JSON.
// run.py prints it but doesn't save it to JSON currently.
// We'll leave it NULL or 0 for now.
$duration_sec = ($data['aircraft']['total_time_sec'] ?? 0) + ($data['spacecraft']['mission_duration_days'] ?? 0) * 86400;

try {
    $pdo = get_db();

    // Check if run_id already exists (idempotency)
    // Note: run_id is passed from run.py. Does `missions` have a `run_id` string column?
    // checking db.php...
    // Schema: id (INT AUTO_INCREMENT), no string `run_id`.
    // The `id` IS the run identifier in DB.
    // If run.py generates a string ID (e.g. timestamp), we should store it in metadata
    // or adding a column `external_id`.
    // For now, we'll store it in metadata.

    $stmt = $pdo->prepare("
        INSERT INTO missions (domain, wind_seed, duration_sec, total_violations, valid, metadata)
        VALUES (:domain, :seed, :dur, :viol, :valid, :meta)
    ");

    // Add run_id to metadata
    $data['run_id'] = $run_id;

    $stmt->execute([
        ':domain' => $domain,
        ':seed'   => $wind_seed,
        ':dur'    => $duration_sec,
        ':viol'   => $violations,
        ':valid'  => $valid,
        ':meta'   => json_encode($data),
    ]);

    $id = $pdo->lastInsertId();
    echo "Success: Stored run '$run_id' as mission ID $id\n";

    // Store metrics in `metrics` table for easier querying if needed
    // (Optional, skipping for brevity unless required)

} catch (Exception $e) {
    echo "Error storing result: " . $e->getMessage() . "\n";
    exit(1);
}
