<?php

/**
 * api.php — AeroPlanX REST API
 * ==============================
 * Provides JSON endpoints for reading mission outputs.
 * The Python run.py writes results to /outputs/*.json;
 * this API reads them and serves them to the frontend.
 *
 * Endpoints:
 *   GET  ?action=summary              → /outputs/summary.json
 *   GET  ?action=missions             → list missions from DB
 *   GET  ?action=outputs              → list all output files
 *   GET  ?action=file&name=<filename> → serve an output JSON or PNG
 *   POST ?action=store                → store mission result in DB
 *
 * AeroPlanX | Unified Mission Planning Framework
 */

header("Content-Type: application/json");
header("Access-Control-Allow-Origin: *");
header("Access-Control-Allow-Methods: GET, POST, OPTIONS");
header("Access-Control-Allow-Headers: Content-Type");

if ($_SERVER['REQUEST_METHOD'] === 'OPTIONS') {
    http_response_code(200);
    exit();
}

require_once __DIR__ . '/db.php';

// Initialise DB on every request (idempotent)
try {
    init_db();
} catch (Exception $e) {
    // DB unavailable — gracefully degrade (file-only mode)
    // Log but continue — outputs will still be served
}

$action = $_GET['action'] ?? 'summary';
$outputs_dir = dirname(__DIR__) . '/outputs';

switch ($action) {

    // ── Summary: read the master outputs/summary.json ────────────────
    case 'summary':
        $path = $outputs_dir . '/summary.json';
        if (!file_exists($path)) {
            http_response_code(404);
            echo json_encode([
                "error" => "Summary not found. Run: python run.py",
                "hint"  => "Execute run.py from the project root first."
            ]);
            break;
        }
        $data = file_get_contents($path);
        echo $data;
        break;

    // ── List all output files available ──────────────────────────────
    case 'outputs':
        if (!is_dir($outputs_dir)) {
            echo json_encode(["files" => [], "message" => "No outputs yet. Run python run.py"]);
            break;
        }
        $files = [];
        foreach (glob($outputs_dir . '/*') as $file) {
            $name = basename($file);
            $ext  = strtolower(pathinfo($name, PATHINFO_EXTENSION));
            $files[] = [
                "name"     => $name,
                "type"     => $ext,
                "size_kb"  => round(filesize($file) / 1024, 1),
                "modified" => date('Y-m-d H:i:s', filemtime($file)),
            ];
        }
        echo json_encode(["files" => $files, "count" => count($files)]);
        break;

    // ── Serve a specific output JSON file ────────────────────────────
    case 'file':
        $name = basename($_GET['name'] ?? '');
        $path = $outputs_dir . '/' . $name;
        if (!$name || !file_exists($path)) {
            http_response_code(404);
            echo json_encode(["error" => "File not found: $name"]);
            break;
        }
        $ext = strtolower(pathinfo($name, PATHINFO_EXTENSION));
        if ($ext === 'json') {
            echo file_get_contents($path);
        } elseif (in_array($ext, ['png', 'jpg'])) {
            header("Content-Type: image/" . $ext);
            header("Content-Length: " . filesize($path));
            readfile($path);
            exit();
        } else {
            http_response_code(415);
            echo json_encode(["error" => "Unsupported file type: $ext"]);
        }
        break;

    // ── List missions from DB ─────────────────────────────────────────
    case 'missions':
        try {
            $pdo = get_db();
            $stmt = $pdo->query("SELECT * FROM missions ORDER BY run_at DESC LIMIT 50");
            $missions = $stmt->fetchAll();
            echo json_encode(["missions" => $missions, "count" => count($missions)]);
        } catch (Exception $e) {
            echo json_encode(["missions" => [], "error" => "DB unavailable: " . $e->getMessage()]);
        }
        break;

    // ── Launch a new mission run ─────────────────────────────────────
    case 'launch':
        if ($_SERVER['REQUEST_METHOD'] !== 'POST') {
            http_response_code(405);
            echo json_encode(["error" => "POST required"]);
            break;
        }

        $run_id = 'mission_' . date('Ymd_His') . '_' . bin2hex(random_bytes(2));
        $run_dir = $outputs_dir . '/run_' . $run_id;

        if (!mkdir($run_dir, 0777, true)) {
            http_response_code(500);
            echo json_encode(["error" => "Failed to create output directory"]);
            break;
        }

        // Command for Windows background execution
        // Assumes python is in PATH.
        $root = dirname(__DIR__);
        $cmd = "start /B python \"$root/run.py\" --run-id=$run_id > \"$run_dir/log.txt\" 2>&1";

        // Use popen to execute without waiting
        pclose(popen($cmd, "r"));

        echo json_encode([
            "success" => true,
            "run_id" => $run_id,
            "status" => "started",
            "message" => "Mission launched in background",
            "output_dir" => "outputs/run_$run_id"
        ]);
        break;

    // ── Check run status ──────────────────────────────────────────────
    case 'status':
        $run_id = $_GET['id'] ?? '';
        if (!$run_id) {
            http_response_code(400);
            echo json_encode(["error" => "Missing id parameter"]);
            break;
        }
        $run_dir = $outputs_dir . '/run_' . $run_id;
        $summary = $run_dir . '/summary.json';

        if (file_exists($summary)) {
            $data = json_decode(file_get_contents($summary), true);
            echo json_encode([
                "run_id" => $run_id,
                "status" => "completed",
                "valid"  => $data['validation_passed'] ?? false,
                "violations" => $data['total_constraint_violations'] ?? 0
            ]);
        } elseif (is_dir($run_dir)) {
            echo json_encode(["run_id" => $run_id, "status" => "running"]);
        } else {
            http_response_code(404);
            echo json_encode(["run_id" => $run_id, "status" => "unknown", "error" => "Run ID not found"]);
        }
        break;

    // ── Store mission result (called from run.py or manually) ─────────
    case 'store':
        if ($_SERVER['REQUEST_METHOD'] !== 'POST') {
            http_response_code(405);
            echo json_encode(["error" => "POST required"]);
            break;
        }
        $body = json_decode(file_get_contents('php://input'), true);
        if (!$body) {
            http_response_code(400);
            echo json_encode(["error" => "Invalid JSON body"]);
            break;
        }
        try {
            $pdo = get_db();
            $stmt = $pdo->prepare("
                INSERT INTO missions (domain, wind_seed, duration_sec, total_violations, valid, metadata)
                VALUES (:domain, :seed, :dur, :viol, :valid, :meta)
            ");
            $stmt->execute([
                ':domain' => $body['domain'] ?? 'both',
                ':seed'   => $body['wind_seed'] ?? null,
                ':dur'    => $body['duration_sec'] ?? null,
                ':viol'   => $body['total_violations'] ?? 0,
                ':valid'  => ($body['valid'] ?? true) ? 1 : 0,
                ':meta'   => json_encode($body),
            ]);
            $id = $pdo->lastInsertId();
            echo json_encode(["success" => true, "mission_id" => $id]);
        } catch (Exception $e) {
            http_response_code(500);
            echo json_encode(["error" => $e->getMessage()]);
        }
        break;

    default:
        http_response_code(400);
        echo json_encode(["error" => "Unknown action: $action"]);
}
