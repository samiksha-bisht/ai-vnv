/**
 * Dynamic chart generation from actual module results.
 * No hardcoded values — every chart is built from the JSON data returned by the pipeline.
 *
 * Color palette:
 */
const C = {
  pass: '#3a9a6b',
  warning: '#c08b2d',
  fail: '#c44a4a',
  info: '#5b8def',
  high: '#e06040',
};

function scoreColor(v, high = 80, low = 50) {
  if (v >= high) return C.pass;
  if (v >= low) return C.warning;
  return C.fail;
}

function statusColor(s) {
  if (!s) return C.info;
  const u = String(s).toUpperCase();
  if (u === 'PASS' || u === 'READY') return C.pass;
  if (u === 'FAIL' || u === 'NOT_READY' || u === 'ERROR') return C.fail;
  return C.warning;
}

/**
 * Build chart configs for a given module from its result data.
 * Returns an array of { title, type, data, domain?, unit? } or empty array.
 */
export function buildModuleCharts(moduleId, result, metricsData) {
  if (!result) return [];
  const charts = [];
  const d = result.details || {};
  const score = result.score ?? 0;

  switch (moduleId) {
    // ─── Requirements Verification ──────────────────────────────────────
    case 'requirement_verification': {
      // Parse summary for counts: "Verification Score: X/100" or detail keys
      const verified = d.total_verified ?? d.verified ?? 0;
      const partial = d.partial ?? 0;
      const notVerified = d.not_verified ?? d.total_not_verified ?? 0;
      const total = d.total_requirements ?? (verified + partial + notVerified);

      if (total > 0) {
        charts.push({
          title: 'Requirements Verification Status',
          type: 'bar',
          data: [
            { name: 'Verified', value: verified, fill: C.pass },
            { name: 'Partial', value: partial, fill: C.warning },
            { name: 'Not Verified', value: notVerified, fill: C.fail },
          ],
        });
      }

      // Score gauge
      charts.push({
        title: 'Verification Score',
        type: 'bar',
        domain: [0, 100],
        unit: '%',
        data: [{ name: 'Score', value: parseFloat(score.toFixed(1)), fill: scoreColor(score) }],
      });
      break;
    }

    // ─── Requirements Validation ────────────────────────────────────────
    case 'requirement_validation': {
      const passed = d.scenarios_passed ?? d.passed ?? 0;
      const failed = d.scenarios_failed ?? d.failed ?? 0;
      const errors = d.errors ?? 0;
      const total = d.total_scenarios ?? d.total ?? (passed + failed + errors);
      const rate = d.success_rate ?? (total > 0 ? (passed / total * 100) : 0);

      charts.push({
        title: 'Scenario Test Results',
        type: 'bar',
        data: [
          { name: 'Passed', value: passed, fill: C.pass },
          { name: 'Failed', value: failed, fill: C.fail },
          { name: 'Errors', value: errors, fill: C.warning },
        ],
      });
      if (rate > 0) {
        charts.push({
          title: 'Success Rate',
          type: 'bar',
          domain: [0, 100],
          unit: '%',
          data: [{ name: 'Success Rate', value: parseFloat(rate.toFixed(1)), fill: scoreColor(rate) }],
        });
      }
      break;
    }

    // ─── Training Validation ────────────────────────────────────────────
    case 'training_validation': {
      const testAcc = d.test_accuracy ?? score;
      // Anomalies often mention train accuracy, cross-val — pull from details
      const data = [
        { name: 'Test Acc.', value: parseFloat(testAcc.toFixed(1)), fill: scoreColor(testAcc) },
      ];
      if (d.train_accuracy != null) {
        data.unshift({ name: 'Train Acc.', value: parseFloat(d.train_accuracy.toFixed(1)), fill: scoreColor(d.train_accuracy) });
      }
      if (d.cross_val_accuracy != null) {
        data.push({ name: 'Cross-Val', value: parseFloat(d.cross_val_accuracy.toFixed(1)), fill: scoreColor(d.cross_val_accuracy) });
      }
      charts.push({ title: 'Training Performance', type: 'bar', domain: [0, 100], unit: '%', data });
      break;
    }

    // ─── Risk Assessment ────────────────────────────────────────────────
    case 'risk_assessment': {
      const riskScore = d.risk_score;
      const posture = d.posture;
      if (riskScore != null) {
        charts.push({
          title: 'Risk Score',
          type: 'bar',
          domain: [0, 25],
          data: [{ name: posture || 'Risk', value: parseFloat(riskScore.toFixed(1)), fill: riskScore > 15 ? C.fail : riskScore > 8 ? C.warning : C.pass }],
        });
      }
      // Overall normalized score
      charts.push({
        title: 'Normalized Risk Score',
        type: 'bar',
        domain: [0, 100],
        unit: '%',
        data: [{ name: 'Score', value: parseFloat(score.toFixed(1)), fill: scoreColor(score) }],
      });
      break;
    }

    // ─── Safety ─────────────────────────────────────────────────────────
    case 'safety': {
      const safetyScore = d.safety_score ?? score;
      const level = d.safety_level ?? '';
      const bars = [];
      bars.push({ name: 'Safety Score', value: parseFloat(safetyScore.toFixed(1)), fill: scoreColor(safetyScore) });
      charts.push({ title: `Safety Assessment — ${level}`, type: 'bar', domain: [0, 100], unit: '%', data: bars });
      break;
    }

    // ─── Security ───────────────────────────────────────────────────────
    case 'security': {
      const secScore = d.security_score ?? score;
      const posture = d.posture ?? '';
      charts.push({
        title: `Security Posture — ${posture}`,
        type: 'bar',
        domain: [0, 100],
        unit: '%',
        data: [{ name: 'Security', value: parseFloat(secScore.toFixed(1)), fill: scoreColor(secScore) }],
      });
      break;
    }

    // ─── Privacy ────────────────────────────────────────────────────────
    case 'privacy': {
      charts.push({
        title: 'Privacy Score',
        type: 'bar',
        domain: [0, 100],
        unit: '%',
        data: [{ name: 'Privacy', value: parseFloat(score.toFixed(1)), fill: scoreColor(score) }],
      });
      break;
    }

    // ─── Robustness ─────────────────────────────────────────────────────
    case 'robustness': {
      const robScore = d.robustness_score ?? score;
      const level = d.level ?? '';
      charts.push({
        title: `Robustness — ${level}`,
        type: 'bar',
        domain: [0, 100],
        unit: '%',
        data: [{ name: 'Robustness', value: parseFloat(robScore.toFixed(1)), fill: scoreColor(robScore) }],
      });
      break;
    }

    // ─── Deployment ─────────────────────────────────────────────────────
    case 'deployment': {
      charts.push({
        title: 'Deployment Readiness',
        type: 'bar',
        domain: [0, 100],
        unit: '%',
        data: [{ name: 'Readiness', value: parseFloat(score.toFixed(1)), fill: scoreColor(score) }],
      });
      break;
    }

    // ─── Criticality Assessment ─────────────────────────────────────────
    case 'criticality_assessment': {
      charts.push({
        title: 'Criticality Score',
        type: 'bar',
        domain: [0, 100],
        unit: '%',
        data: [{ name: 'Criticality', value: parseFloat(score.toFixed(1)), fill: scoreColor(score) }],
      });
      break;
    }

    // ─── Module Criticality ─────────────────────────────────────────────
    case 'module_criticality': {
      charts.push({
        title: 'Module Criticality Score',
        type: 'bar',
        domain: [0, 100],
        unit: '%',
        data: [{ name: 'Criticality', value: parseFloat(score.toFixed(1)), fill: scoreColor(score) }],
      });
      break;
    }

    // ─── Metrics Module (special — uses metricsData) ────────────────────
    case 'metrics': {
      if (metricsData?.metrics) {
        const metricBars = metricsData.metrics.map(m => ({
          name: m.name.length > 22 ? m.name.substring(0, 20) + '…' : m.name,
          fullName: m.name,
          value: typeof m.value === 'number' ? parseFloat(m.value.toFixed(1)) : 0,
          target: m.target,
          status: m.status,
          unit: m.unit,
          fill: statusColor(m.status),
        }));
        charts.push({
          title: 'V&V Metrics — Actual Values',
          type: 'horizontalBar',
          domain: [0, 110],
          data: metricBars,
        });
      }
      break;
    }

    default: {
      // Generic score chart for any module with data
      if (score > 0) {
        charts.push({
          title: 'Module Score',
          type: 'bar',
          domain: [0, 100],
          unit: '%',
          data: [{ name: 'Score', value: parseFloat(score.toFixed(1)), fill: scoreColor(score) }],
        });
      }
    }
  }

  return charts;
}
