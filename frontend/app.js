/**
 * app.js — AeroPlanX Frontend Dashboard Logic
 * =============================================
 * Fetches mission outputs from the PHP API and populates the dashboard.
 * No heavy frameworks — vanilla JS only.
 */

const API_BASE = '/AeroPlanX/backend/api.php';
const IMGS_BASE = '/AeroPlanX/outputs/';

// ── Tab navigation ─────────────────────────────────────────────────────────
document.querySelectorAll('.tab-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    const target = btn.dataset.tab;
    document.querySelectorAll('.tab-btn').forEach(b => {
      b.classList.remove('active');
      b.setAttribute('aria-selected', 'false');
    });
    document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
    btn.classList.add('active');
    btn.setAttribute('aria-selected', 'true');
    document.getElementById(`panel-${target}`).classList.add('active');
  });
});

// ── Utility helpers ────────────────────────────────────────────────────────
function fmt(val, decimals = 2) {
  if (val === undefined || val === null) return '—';
  if (typeof val === 'boolean') return val ? '✓ Yes' : '✗ No';
  if (typeof val === 'number') return Number.isInteger(val) ? val : val.toFixed(decimals);
  return String(val);
}

function setEl(id, val) {
  const el = document.getElementById(id);
  if (el) el.textContent = fmt(val);
}

function tryLoadImage(imgId, placeholderId, src) {
  const img = document.getElementById(imgId);
  const ph  = document.getElementById(placeholderId);
  if (!img) return;
  img.src = src;
  img.onload = () => {
    img.style.display = 'block';
    if (ph) ph.style.display = 'none';
  };
  img.onerror = () => {
    img.style.display = 'none';
    if (ph) ph.style.display = 'block';
  };
}

function populateTable(tbodyId, data) {
  const tbody = document.getElementById(tbodyId);
  if (!tbody) return;
  tbody.innerHTML = '';
  const skip = ['domain', 'violation_breakdown'];
  Object.entries(data).forEach(([k, v]) => {
    if (skip.includes(k)) return;
    if (typeof v === 'object' && v !== null) return; // Skip nested objects
    const tr = document.createElement('tr');
    const label = k.replaceAll('_', ' ').replace(/\b\w/g, c => c.toUpperCase());
    tr.innerHTML = `<td>${label}</td><td>${fmt(v)}</td>`;
    tbody.appendChild(tr);
  });
}

// ── Load summary JSON from API ─────────────────────────────────────────────
async function loadDashboard() {
  const statusEl = document.getElementById('global-status');
  const dotEl    = statusEl.querySelector('.dot');

  try {
    const res = await fetch(`${API_BASE}?action=summary`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    if (data.error) {
      statusEl.innerHTML = `<span class="dot err"></span> ${data.error}`;
      return;
    }

    // ── Global status ──────────────────────────────────────────────
    const valid = data.validation_passed;
    const totalViol = data.total_constraint_violations ?? 0;
    dotEl.className = 'dot ' + (valid ? 'ok' : 'err');
    statusEl.querySelector('span:last-child') ?.remove();
    statusEl.appendChild(Object.assign(document.createElement('span'), {
      textContent: valid ? 'Validation Passed' : `${totalViol} Violations`
    }));

    // ── Overview KPIs ──────────────────────────────────────────────
    const violEl = document.getElementById('kpi-violations-val');
    if (violEl) {
      violEl.textContent = totalViol;
      violEl.className = 'kpi-value ' + (totalViol === 0 ? 'green' : 'red');
    }
    document.getElementById('kpi-violations')?.classList.toggle('good', totalViol === 0);

    const ac = data.aircraft || {};
    const sc = data.spacecraft || {};
    const mc = data.monte_carlo || {};

    setEl('kpi-ac-time',   ac.total_time_min ? ac.total_time_min.toFixed(1) + ' min' : '—');
    setEl('kpi-sc-days',   sc.mission_duration_days ? sc.mission_duration_days.toFixed(2) + ' days' : '—');
    setEl('kpi-science',   sc.science_delivered ? sc.science_delivered.toFixed(1) + ' AU' : '—');
    setEl('kpi-mc-rate',   mc.success_rate !== undefined ? (mc.success_rate * 100).toFixed(0) + '%' : '—');

    const validEl = document.getElementById('kpi-valid');
    if (validEl) {
      validEl.textContent = valid ? '✓ PASSED' : '✗ FAILED';
      validEl.className   = 'kpi-value ' + (valid ? 'green' : 'red');
    }

    // ── Aircraft Tab ───────────────────────────────────────────────
    if (Object.keys(ac).length > 0) {
      populateTable('ac-metrics-body', ac);
      const status = document.getElementById('ac-constraint-status');
      if (status) {
        const viol = ac.constraint_violations ?? 0;
        status.className = 'constraint-status ' + (viol === 0 ? 'constraint-ok' : 'constraint-fail');
        status.textContent = viol === 0
          ? `✓ All constraints satisfied (0 violations)`
          : `✗ ${viol} constraint violation(s) detected`;
      }
    }

    tryLoadImage('ac-traj-img',   'ac-traj-placeholder',   `${IMGS_BASE}aircraft_trajectory_seed42.png`);
    tryLoadImage('ac-energy-img', 'ac-energy-placeholder', `${IMGS_BASE}aircraft_energy_seed42.png`);

    // ── Spacecraft Tab ─────────────────────────────────────────────
    if (Object.keys(sc).length > 0) {
      populateTable('sc-metrics-body', sc);

      const collected = sc.science_collected || 0;
      const delivered = sc.science_delivered || 0;
      const pct = collected > 0 ? Math.min((delivered / collected) * 100, 100) : 0;
      const fill = document.getElementById('science-bar-fill');
      if (fill) fill.style.width = pct + '%';
      setEl('science-collected-lbl', `Collected: ${collected.toFixed(1)} AU`);
      setEl('science-delivered-lbl', `Delivered: ${delivered.toFixed(1)} AU`);
    }

    tryLoadImage('sc-timeline-img', 'sc-timeline-placeholder', `${IMGS_BASE}spacecraft_timeline.png`);
    tryLoadImage('sc-energy-img',   'sc-energy-placeholder',   `${IMGS_BASE}spacecraft_energy_science.png`);
    tryLoadImage('sc-track-img',    'sc-track-placeholder',    `${IMGS_BASE}spacecraft_ground_track.png`);

    // ── Validation Tab ─────────────────────────────────────────────
    setEl('mc-n-runs',    mc.n_runs);
    setEl('mc-p-success', mc.success_rate !== undefined ? (mc.success_rate * 100).toFixed(0) + '%' : '—');
    setEl('mc-g-success', mc.greedy_success_rate !== undefined ? (mc.greedy_success_rate * 100).toFixed(0) + '%' : '—');
    setEl('mc-violations', mc.total_violations ?? 0);

    tryLoadImage('mc-comparison-img', 'mc-comparison-placeholder', `${IMGS_BASE}monte_carlo_comparison.png`);
    tryLoadImage('mc-success-img',    'mc-success-placeholder',    `${IMGS_BASE}monte_carlo_success_rate.png`);

  } catch (err) {
    dotEl.className = 'dot err';
    statusEl.querySelector('span:last-child') ?.remove();
    const msg = document.createElement('span');
    msg.textContent = 'No data — run python run.py first';
    statusEl.appendChild(msg);
    console.warn('[AeroPlanX] Dashboard load error:', err.message);
  }
}

// ── Init ───────────────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  loadDashboard();
  const btn = document.getElementById('btn-launch');
  if (btn) btn.addEventListener('click', launchMission);
});

// Auto-refresh every 30s while page is open
setInterval(loadDashboard, 30000);

// ── Launch Logic ───────────────────────────────────────────────────────────
async function launchMission() {
  const btn = document.getElementById('btn-launch');
  if (btn.disabled) return;
  
  btn.disabled = true;
  const originalText = btn.textContent;
  btn.textContent = '⏳ Launching...';
  
  try {
    const res = await fetch(`${API_BASE}?action=launch`, { method: 'POST' });
    const data = await res.json();
    
    if (!data.success) throw new Error(data.error || 'Launch failed');
    
    btn.textContent = '🚀 Running...';
    
    // Poll for status
    const runId = data.run_id;
    const pollInterval = setInterval(async () => {
      try {
        const sRes = await fetch(`${API_BASE}?action=status&id=${runId}`);
        const sData = await sRes.json();
        
        if (sData.status === 'completed') {
          clearInterval(pollInterval);
          btn.textContent = '✓ Complete';
          btn.style.background = 'var(--green)';
          setTimeout(() => {
            btn.disabled = false;
            btn.textContent = originalText;
            btn.style.background = '';
            loadDashboard(); // Refresh data
          }, 2000);
        } else if (sData.error) {
           throw new Error(sData.error);
        }
      } catch (e) {
        clearInterval(pollInterval);
        console.error(e);
        btn.textContent = '⚠ Error';
        btn.style.background = 'var(--red)';
        setTimeout(() => {
            btn.disabled = false;
            btn.textContent = originalText;
            btn.style.background = '';
        }, 3000);
      }
    }, 2000); // Check every 2s
    
  } catch (err) {
    console.error(err);
    alert('Failed to launch mission: ' + err.message);
    btn.disabled = false;
    btn.textContent = originalText;
  }
}
