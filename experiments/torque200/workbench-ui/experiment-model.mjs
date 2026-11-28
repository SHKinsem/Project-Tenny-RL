// Presentation only: all aggregation, pairing and stage selection come from the server.
const finite = value => typeof value === 'number' && Number.isFinite(value);
const sameSeed = (left, right) => typeof left === typeof right && Object.is(left, right);
const metricNames = {
  max_xy_displacement_m: '最大位移', rms_xy_displacement_m: '位移 RMS',
  last_10s_mean_xy_displacement_m: '末10秒平均位移', horizontal_speed_rms_m_s: '水平速度 RMS',
  pitch_error_rms_deg: '俯仰误差 RMS', in_band_seconds_after_settling: '姿态合格时间',
  within_1cm_seconds_after_settling: '1cm 内累计时间',
};

export function metricLabel(metric = {}) {
  if (metric.label) return metric.label;
  const match = String(metric.id || '').match(/^first_(\d+)s_(.+)$/);
  return match ? `${match[1]}秒 · ${metricNames[match[2]] || match[2]}` : metric.id || '指标未知';
}

export function displayUnit(metric = {}) {
  return { m: 'mm', 'm/s': 'mm/s', deg: '°', s: '秒' }[metric.unit] || metric.unit || '';
}

export function formatExperimentValue(value, metric = {}, { signed = false, unit = false } = {}) {
  if (!finite(value)) return '未知';
  const number = value * (['m', 'm/s'].includes(metric.unit) ? 1000 : 1);
  const digits = metric.unit === 'deg' ? 4 : 3;
  let formatted = number !== 0 && Math.abs(number) < 10 ** -digits ? number.toExponential(3) : number.toFixed(digits);
  if (signed && number > 0) formatted = '+' + formatted;
  return formatted + (unit && displayUnit(metric) ? ' ' + displayUnit(metric) : '');
}

export function rawValueTitle(value, metric = {}) {
  return finite(value) ? `原值 ${String(value)} ${metric.unit || ''}`.trim() : '未测量、缺失或不具备评价资格；不补零。';
}

export function initialMetric(detail) {
  const metrics = detail?.metrics || detail?.report?.metrics || [];
  return metrics.find(metric => metric.id === 'first_120s_last_10s_mean_xy_displacement_m')?.id || metrics[0]?.id || '';
}

export function pairedView(detail, partitionId, metricId) {
  const report = detail?.report || {}, metric = (detail?.metrics || report.metrics || []).find(item => item.id === metricId) || { id: metricId };
  const baseline = report.comparison?.baseline, treatment = report.comparison?.treatment;
  const base = report.condition_summaries?.[baseline]?.[partitionId];
  const changed = report.condition_summaries?.[treatment]?.[partitionId];
  const pairs = report.paired_results?.[partitionId] || [];
  const rows = (report.seeds || []).map(seed => {
    const before = base?.seed_results?.find(item => sameSeed(item.seed, seed));
    const after = changed?.seed_results?.find(item => sameSeed(item.seed, seed));
    const pair = pairs.find(item => sameSeed(item.seed, seed));
    return { seed, baseline: before?.values?.[metricId] ?? null, treatment: after?.values?.[metricId] ?? null,
      delta: pair?.values?.[metricId] ?? null, eligible: pair?.eligible?.[metricId] === true,
      improved: pair?.improved?.[metricId] ?? null,
      baselineMissing: before?.missing_cases?.[metricId] || [], treatmentMissing: after?.missing_cases?.[metricId] || [] };
  });
  return { metric, rows, baselineId: baseline, treatmentId: treatment,
    baselineLabel: report.conditions?.find(item => item.id === baseline)?.label || baseline || '基线',
    treatmentLabel: report.conditions?.find(item => item.id === treatment)?.label || treatment || '对照',
    baselineSummary: base?.metrics?.[metricId] || {}, treatmentSummary: changed?.metrics?.[metricId] || {},
    summary: report.paired_summaries?.[partitionId]?.[metricId] || {} };
}

export function evidenceLabel(evidence) {
  return { descriptor_only: '仅回放描述', recorded_full_parameters: '记录时完整参数',
    full_parameters_verified_at_run: '记录时完整参数', unknown: '参数证据未知' }[evidence?.kind] || '参数证据未知';
}

export function assetURL(detail, assetId) {
  const query = new URLSearchParams({ studyId: detail.study.id, assetId });
  if (detail.revision) query.set('revision', detail.revision);
  return '/api/workbench/v1/experiment-asset?' + query.toString();
}

export function stageView(detail) {
  const id = detail?.selection?.metric || 'first_30s_rms_xy_displacement_m';
  const metric = (detail?.metrics || detail?.report?.metrics || []).find(item => item.id === id) || { id, unit: 'm' };
  return { metric, rows: (detail?.snapshots || []).map(snapshot => ({ ...snapshot,
    value: snapshot.values?.[id] ?? null, qualified: snapshot.eligible?.[id] === true,
    evidence: evidenceLabel(snapshot.parameterEvidence),
    recordedEvidence: snapshot.recordedParameterEvidence ? evidenceLabel(snapshot.recordedParameterEvidence) : detail?.recordedParameterEvidence?.snapshotId === snapshot.id ? evidenceLabel(detail.recordedParameterEvidence) : null,
  })) };
}
