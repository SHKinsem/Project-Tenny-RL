import test from 'node:test';
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { assetURL, evidenceLabel, formatExperimentValue, initialMetric, metricLabel, pairedView, stageView } from './experiment-model.mjs';

const archive = new URL('../../../docs/archives/balance-20261117/experiment-toolkit-20261117/wheel-hold-ablation-20261116-report.json', import.meta.url);
const report = JSON.parse(await readFile(archive, 'utf8'));
const metric = { id: 'first_120s_last_10s_mean_xy_displacement_m', unit: 'm', direction: 'min' };

test('actual archived paired report retains all three seed values and converts metres only for display', () => {
  const detail = { report, metrics: report.metrics };
  const view = pairedView(detail, 'primary', metric.id);
  assert.equal(view.rows.length, 3);
  assert.equal(view.rows[0].baseline, 0.01350048537423536);
  assert.equal(view.rows[0].delta, -0.0070015008059086305);
  assert.equal(view.summary.median, -0.0070015008059086305);
  assert.equal(formatExperimentValue(view.baselineSummary.median, metric), '13.500');
  assert.equal(formatExperimentValue(view.treatmentSummary.median, metric), '6.499');
  assert.equal(formatExperimentValue(view.summary.median, metric, { signed: true, unit: true }), '-7.002 mm');
  assert.equal(view.summary.improved_seed_count, 3);
  assert.equal(initialMetric(detail), metric.id);
});

test('heldout partition uses the server report and never increases the training seed count', () => {
  const heldout = pairedView({ report }, 'heldout', metric.id);
  assert.deepEqual(heldout.rows.map(row => row.seed), report.seeds);
  assert.equal(heldout.rows[2].treatment, report.condition_summaries.weak_wheel.heldout.seed_results[2].values[metric.id]);
  assert.equal(heldout.summary, report.paired_summaries.heldout[metric.id]);
});

test('zero, unknown, tiny values and negative improvements have distinct presentation', () => {
  assert.equal(formatExperimentValue(0, metric), '0.000');
  assert.equal(formatExperimentValue(null, metric), '未知');
  assert.equal(formatExperimentValue(Infinity, metric), '未知');
  assert.equal(formatExperimentValue(1e-10, metric), '1.000e-7');
  assert.equal(formatExperimentValue(.0392646, { unit: 'deg' }, { signed: true }), '+0.0393');
  assert.equal(metricLabel(metric), '120秒 · 末10秒平均位移');
});

test('seed identity and server-provided differences are preserved without recalculating statistics', () => {
  const detail = { report: { seeds: [0, '0'], comparison: { baseline: 'a', treatment: 'b' },
    condition_summaries: { a: { primary: { seed_results: [{ seed: 0, values: { x: 10 } }, { seed: '0', values: { x: null } }] } },
      b: { primary: { seed_results: [{ seed: 0, values: { x: 30 } }] } } },
    paired_results: { primary: [{ seed: 0, values: { x: 999 }, eligible: { x: true } }, { seed: '0', values: { x: null }, eligible: { x: false } }] },
    paired_summaries: { primary: { x: { median: 123, missing_count: 1 } } } } };
  const result = pairedView(detail, 'primary', 'x');
  assert.equal(result.rows[0].delta, 999); assert.equal(result.summary.median, 123);
  assert.equal(result.rows[1].baseline, null); assert.equal(result.rows[1].eligible, false);
});

test('stage eligibility and recommendations stay as supplied; historical parameter evidence grants no control', () => {
  const detail = { selection: { metric: 'x' }, metrics: [{ id: 'x', unit: 'm' }],
    recordedParameterEvidence: { snapshotId: 'recorded', kind: 'recorded_full_parameters', canResume: false },
    snapshots: [{ id: 'early-fall', values: { x: .00001 }, eligible: { x: false }, recommended: false },
      { id: 'recorded', values: { x: null }, eligible: { x: false }, recommended: false,
        parameterEvidence: { kind: 'unknown', canResume: false, canPreview: false } }] };
  const rows = stageView(detail).rows;
  assert.equal(rows[0].qualified, false); assert.equal(rows[0].recommended, false);
  assert.equal(rows[1].recordedEvidence, '记录时完整参数'); assert.equal(rows[1].parameterEvidence.canResume, false);
  assert.equal(evidenceLabel({ kind: 'descriptor_only' }), '仅回放描述');
});

test('registered assets carry the study revision and encoded opaque identifiers', () => {
  const path = assetURL({ study: { id: 'id/with ?' }, revision: 'sha256:a' }, 'selected-evidence');
  const url = new URL(path, 'http://localhost');
  assert.equal(url.pathname, '/api/workbench/v1/experiment-asset');
  assert.equal(url.searchParams.get('studyId'), 'id/with ?');
  assert.equal(url.searchParams.get('revision'), 'sha256:a');
  assert.equal(url.searchParams.has('path'), false);
});
