import { assetSha256 } from './legwheel-digest.mjs';
import { createNetworkFigure } from './legwheel-network.mjs';
import { createPolicyEditor } from './legwheel-editor.mjs';
import { createLegwheelDrive } from './legwheel-drive.mjs';

const API = '/api/workbench/v1/legwheel';
const idPattern = /^[0-9a-f]{32}$/;
const policyPattern = /^[a-z0-9][a-z0-9_.-]{0,95}$/;
const fingerprintPattern = /^[a-f0-9]{64}$/;
const statusLabel = { idle: '等待', running: '进行中', succeeded: '已完成', failed: '失败' };
const progressLabel = {
  verifying_assets: '正在检查模型文件',
  author_kinematic: '正在核对传感器读数',
  author_closed_loop: '正在用原作者的策略运行仿真',
  training: '正在从零短训',
  saving: '正在保存检查点',
  reloading: '正在重新加载保存的模型',
  evaluating: '正在测试机器人能保持平衡多久',
  complete: '已保存结果',
};
const errorsLabel = {
  dpsi: '航向误差正弦', ds_l: '左轮观测角差', ds_r: '右轮观测角差',
  s0: '轮角锚点', yaw0: '航向锚点', slots_equal: '左右共模轮角槽一致性',
};
const probeLabel = {
  reset_matches_env: '重置观测一致', common_mode_ds: '共模轮转改变轮角差', differential_ds_zero: '差速轮转保持共模轮角差',
  vx_freezes_heading: '纵向指令冻结航向锚点', yaw_freezes_position: '转向指令冻结位置锚点', clip_obs_not_anchor: '仅限幅观测量',
};
const commandLabel = { stand: '静止', forward: '前进', backward: '后退', yaw_left: '左转', yaw_right: '右转', stand2: '恢复静止' };
const stopLabel = { pitch_limit: '俯仰超限', roll_limit: '横滚超限', environment_done: '到达环境终止条件', time_limit: '到达评价时限' };

export function matchAssetFiles(expected, files) {
  if (!Array.isArray(expected) || !expected.length) throw new Error('模板缺少资产清单。');
  const picked = new Map();
  for (const file of files) {
    const path = file.webkitRelativePath || file.name;
    if (typeof path !== 'string' || !path || picked.has(path)) throw new Error('所选目录包含重复或无效路径。');
    picked.set(path, file);
  }
  const paths = expected.map(record => record.path);
  const matchTree = relativePaths => [...picked.keys()].flatMap(path => {
    const first = relativePaths[0];
    if (path !== first && !path.endsWith('/' + first)) return [];
    const prefix = path.slice(0, path.length - first.length);
    if (relativePaths.every(relative => picked.has(prefix + relative))) {
      return [relativePaths.map(relative => picked.get(prefix + relative))];
    }
    return [];
  });
  const trees = matchTree(paths);
  if (!trees.length && paths.every(path => path.startsWith('assets/'))) trees.push(...matchTree(paths.map(path => path.slice(7))));
  if (trees.length !== 1) throw new Error(trees.length ? '所选目录包含多份完整模板。请只选择一份 assets。' : '所选目录缺少完整模板文件或目录结构。请保留 assets 内的相对路径。');
  return expected.map((record, index) => ({ record, file: trees[0][index] }));
}

export async function checkLocalAssets(expected, files, { subtle = globalThis.crypto?.subtle, onFile = () => {} } = {}) {
  const matches = matchAssetFiles(expected, files);
  const verified = [];
  for (const { record, file } of matches) {
    if (file.size !== record.bytes) throw new Error(record.path + ' 的文件大小与内置原版不一致。');
    onFile(record.path, verified.length, matches.length);
    const sha256 = await assetSha256(await file.arrayBuffer(), subtle);
    if (sha256 !== record.sha256) throw new Error(record.path + ' 的文件哈希与内置原版不一致。');
    verified.push({ path: record.path, bytes: file.size, sha256 });
  }
  return verified;
}

const h = (tag, className = '', text) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = String(text);
  return node;
};
const number = value => Number.isFinite(value) ? value.toLocaleString('zh-CN', { maximumFractionDigits: 6 }) : '—';
const seconds = value => Number.isFinite(value) ? number(value) + ' 秒' : '—';
const errorValue = value => typeof value === 'boolean' ? (value ? '一致' : '不一致')
  : Number.isFinite(value) ? (value === 0 ? '0' : value.toExponential(3)) : '—';
const identifier = value => typeof value === 'string' && idPattern.test(value) ? value : null;
const policyIdentifier = value => typeof value === 'string' && policyPattern.test(value) ? value : null;
const sourceName = value => value === 'local' ? '本机原版模型' : value === 'builtin' ? '内置原版模型' : '来源未记录';
const statusOf = (experiment, key) => experiment?.stages?.[key]?.status || 'idle';
const running = experiment => ['import', 'verify', 'train'].some(key => statusOf(experiment, key) === 'running');
const stageIds = ['setup', 'import', 'verify', 'train', 'evaluation'];
const evaluationPhases = new Set(['reloading', 'evaluating', 'complete']);
const primaryStep = key => key === 'import' ? 'setup' : key;

export function experimentFlow({ experimentId, experiment } = {}) {
  const statuses = Object.fromEntries(stageIds.map(key => [key, 'idle']));
  if (experimentId && !experiment) return { current: null, statuses };
  if (!experiment) {
    statuses.setup = 'ready';
    return { current: 'setup', statuses };
  }
  statuses.setup = 'succeeded';
  for (const stage of ['import', 'verify', 'train']) statuses[stage] = statusOf(experiment, stage);
  for (const [index, stage] of ['import', 'verify', 'train'].entries()) {
    if (statuses[stage] === 'succeeded') continue;
    if (statuses[stage] === 'idle') statuses[stage] = 'ready';
    if (index === 2 && statuses.train === 'running' && evaluationPhases.has(experiment.stages.train.progress?.stage)) {
      statuses.train = 'succeeded';
      statuses.evaluation = 'running';
      return { current: 'evaluation', statuses };
    }
    return { current: stage, statuses };
  }
  statuses.evaluation = experiment.stages.train.report?.evaluation ? 'succeeded' : 'unavailable';
  return { current: 'evaluation', statuses };
}

function requestIdentifier() {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), byte => byte.toString(16).padStart(2, '0')).join('');
}

export function resolvePolicySelection(modules, defaultId, { experimentId, experiment, draftId, expectedFingerprint } = {}) {
  if (experimentId) return { scope: 'saved', module: experiment?.policyModule || null };
  const id = draftId || defaultId;
  return { scope: 'draft', module: modules.find(item => item.id === id
    && (!expectedFingerprint || item.fingerprint === expectedFingerprint)) || null };
}

function draftLink(module = null) {
  const query = new URLSearchParams({ new: '1' });
  if (module?.id) query.set('policy', module.id);
  if (fingerprintPattern.test(module?.fingerprint || '')) query.set('policyFingerprint', module.fingerprint);
  return '/legwheel?' + query;
}

function table(headers, rows, label) {
  const wrap = h('div', 'table-scroll'), element = h('table'), head = h('thead'), row = h('tr');
  wrap.tabIndex = 0; wrap.setAttribute('role', 'region'); wrap.setAttribute('aria-label', label);
  for (const title of headers) { const cell = h('th', '', title); cell.scope = 'col'; row.append(cell); }
  head.append(row);
  const body = h('tbody');
  for (const values of rows) {
    const line = h('tr');
    for (const value of values) line.append(h('td', '', value ?? '—'));
    body.append(line);
  }
  element.append(head, body); wrap.append(element);
  return wrap;
}
function info(title, ...contents) {
  const details = h('details');
  details.append(h('summary', '', title), ...contents);
  return details;
}
function stats(values) {
  const list = h('dl', 'stats');
  for (const [name, value] of values) {
    const entry = h('div');
    entry.append(h('dt', '', name), h('dd', '', value ?? '—')); list.append(entry);
  }
  return list;
}
function fieldTable(label, spec, actions = false) {
  const fields = Array.isArray(spec?.fields) ? spec.fields : [];
  const headers = actions ? ['索引', '动作', '目标单位', '缩放', '执行器'] : ['索引', '内容', '单位'];
  return info(label + (Number.isFinite(spec?.size) ? ' · ' + spec.size + ' 维' : ''),
    fields.length ? table(headers, fields.map(field => actions
      ? [field.index, field.label || field.name, field.targetUnit || field.unit, field.scale, field.actuator]
      : [field.index, field.label || field.name, field.unit]), label)
      : h('p', 'hint', '未报告逐维字段。'));
}
function sameInterfaceSources(left, right) {
  return Array.isArray(left) && Array.isArray(right) && left.length > 0 && left.length === right.length
    && left.every(source => right.some(other => source.path === other.path && source.sha256 === other.sha256));
}

function interfaceDetails(template) {
  const value = template.interface || {};
  const rows = [
    stats([['控制频率', Number.isFinite(value.controlHz) ? value.controlHz + ' Hz' : '—'],
      ['物理频率', Number.isFinite(value.physicsHz) ? value.physicsHz + ' Hz' : '—']]),
    fieldTable('Actor 观测', value.observation?.actor),
    fieldTable('Critic 观测', value.observation?.critic),
    fieldTable('动作', value.action, true),
  ];
  if (Array.isArray(value.actuators) && value.actuators.length) {
    rows.push(info('MuJoCo 执行器 · ' + value.actuators.length,
      table(['名称', '类型', '关节', '控制范围', '单位'], value.actuators.map(item => [
        item.name, ({ position: '位置', motor: '电机' })[item.kind] || item.kind, item.joint, item.ctrlRange?.join(' 至 '), item.unit,
      ]), 'MuJoCo 执行器')));
  }
  if (Array.isArray(value.sensors) && value.sensors.length) {
    rows.push(info('MuJoCo 传感器 · ' + value.sensors.length,
      table(['名称', '类型', '坐标系', '维数', '单位'], value.sensors.map(item => [
        item.name, item.kind, ({ 'site-local': '局部', world: '世界', joint: '关节' })[item.frame] || item.frame, item.size, item.unit,
      ]), 'MuJoCo 传感器')));
  }
  if (Array.isArray(template.files) && template.files.length) {
    rows.push(info('原版资产清单 · ' + template.files.length,
      h('p', 'hint', '入口 ' + (template.entrypoint || '—')),
      h('code', '', template.assetDigest || '—'),
      table(['文件', '字节'], template.files.map(file => [file.path, number(file.bytes)]), '原版资产清单')));
  }
  return rows;
}

function authorResults(report) {
  const run = report?.closedLoop;
  if (!run) return [];
  const results = [stats([
    ['闭环对照步数', number(run.stepsCompared)],
    ['仿真时长', seconds(run.simulatedSeconds)],
    ['核验失败', number(run.failures)],
    ['摔倒重置', number(run.resets)],
  ])];
  if (run.maxErrors && typeof run.maxErrors === 'object') {
    results.push(info('观测与锚点误差',
      table(['量', '最大误差 / 一致性'], Object.entries(run.maxErrors).map(([key, value]) => [errorsLabel[key] || key, errorValue(value)]), '作者策略核验误差')));
  }
  if (Array.isArray(report.kinematic)) {
    results.push(info('运动学探针', table(['核验项', '结果'],
      report.kinematic.map(item => [probeLabel[item.name] || item.name, item.ok === true ? '通过' : '未通过']), '作者运动学探针')));
  }
  if (Array.isArray(run.commandSegments)) {
    results.push(info('六段闭环指令', table(['阶段', '起点', '纵向速度（m/s）', '角速度（rad/s）'],
      run.commandSegments.map(item => [commandLabel[item.id] || item.id, seconds(item.startSeconds),
        number(item.command?.[0]), number(item.command?.[1])]), '作者闭环指令')));
  }
  if (run.authorCheckpoint || run.authorPolicySha256) {
    results.push(info('作者权重来源', stats([['检查点', run.authorCheckpoint], ['策略 SHA-256', run.authorPolicySha256]])));
  }
  return results;
}

function traceCurve(series, column, label) {
  const valid = series.filter(row => Array.isArray(row) && Number.isFinite(row[0]) && Number.isFinite(row[column]));
  if (valid.length < 2) return null;
  const section = h('section'), canvas = h('canvas', 'curve');
  const firstTime = valid[0][0], lastTime = valid.at(-1)[0];
  const values = valid.map(row => row[column]), lower = Math.min(...values), upper = Math.max(...values);
  canvas.width = 640; canvas.height = 100;
  canvas.setAttribute('role', 'img');
  canvas.setAttribute('aria-label', label + '，实际记录范围 ' + number(lower) + ' 至 ' + number(upper));
  section.append(h('h4', '', label), canvas, h('p', 'hint', seconds(firstTime) + ' 至 ' + seconds(lastTime) + ' · ' + number(lower) + ' 至 ' + number(upper)));
  const drawing = canvas.getContext('2d');
  if (!drawing) return section;
  drawing.strokeStyle = '#c2c2c2'; drawing.lineWidth = 1.4;
  drawing.beginPath();
  for (const [index, point] of valid.entries()) {
    const x = 6 + (canvas.width - 12) * (point[0] - firstTime) / Math.max(lastTime - firstTime, 0.001);
    const y = upper === lower ? 50 : 93 - 86 * (point[column] - lower) / (upper - lower);
    if (index === 0) drawing.moveTo(x, y); else drawing.lineTo(x, y);
  }
  drawing.stroke();
  return section;
}
function checkpointResults(report) {
  const train = report?.training;
  if (!train) return [];
  const module = train.policyModule;
  const exportSupported = train.exportSupported ?? module?.exportSupported;
  const exportDetail = exportSupported === false
    ? [['ESP32 导出', '此策略模块暂不支持']]
    : Number.isFinite(train.exportMaxAbsError) ? [['部署导出动作最大误差', errorValue(train.exportMaxAbsError)]] : [];
  return [
    h('h3', '', '训练记录'),
    stats([
      ['仿真训练总步数', number(train.steps) + ' 步'],
      ['并行训练环境', number(train.trainEnvironments)],
      ['运行设备', train.device?.toUpperCase()],
      ['训练耗时', Number.isFinite(train.elapsedSeconds) ? '约 ' + number(Math.round(train.elapsedSeconds * 10) / 10) + ' 秒' : '—'],

    ]),
    info('权重文件与导出校验', stats([
      ['检查点', train.checkpoint], ...exportDetail,
      ['检查点 SHA-256', train.checkpointSha256],
      ...(train.exportSha256 ? [['导出 SHA-256', train.exportSha256]] : []),
    ])),
  ];
}
export function evaluationSummary(report) {
  const evaluation = report?.evaluation;
  if (!evaluation) return null;
  const reasons = typeof evaluation.terminationReason === 'string' ? evaluation.terminationReason.split('+') : [];
  const names = { pitch_limit: '机身前后倾斜超过限制', roll_limit: '机身左右倾斜超过限制',
    environment_done: '仿真触发终止条件', time_limit: '达到计划时限' };
  const reason = reasons.filter(Boolean).map(key => names[key] || key).join('、');
  const early = evaluation.terminated === true;
  const outcome = early ? (reason ? reason + '，评估提前结束。' : '评估提前结束，未记录具体原因。')
    : evaluation.terminated === false ? '机器人跑完了本次评估。' : (reason || '本次评估未记录终止状态。');
  return { early, outcome, seconds: number(evaluation.simulatedSeconds), steps: number(evaluation.controlSteps),
    planned: number(evaluation.requestedControlSteps), training: Number.isFinite(report.training?.steps) ? number(report.training.steps) : null };
}

function pitchFigure(evaluation) {
  const time = evaluation.seriesColumns?.indexOf('timeSeconds') ?? -1;
  const pitch = evaluation.seriesColumns?.indexOf('pitchDegrees') ?? -1;
  if (time < 0 || pitch < 0 || !Array.isArray(evaluation.series) || evaluation.series.length > 601) return null;
  const samples = evaluation.series.filter(row => Number.isFinite(row?.[time]) && Number.isFinite(row?.[pitch]));
  if (samples.length < 2) return null;
  const first = samples[0][time], last = samples.at(-1)[time];
  if (last <= first) return null;
  const values = samples.map(row => row[pitch]);
  const low = Math.min(...values, 0), high = Math.max(...values, 0);
  const xy = samples.map(row => [3 + 274 * (row[time] - first) / (last - first),
    82 - 76 * (row[pitch] - low) / Math.max(high - low, .01)]);
  const svg = name => document.createElementNS('http://www.w3.org/2000/svg', name);
  const figure = h('figure', 'pitch-figure'), chart = svg('svg');
  chart.setAttribute('viewBox', '0 0 282 88'); chart.setAttribute('aria-hidden', 'true');
  chart.setAttribute('preserveAspectRatio', 'none');
  const line = svg('polyline'); line.setAttribute('points', xy.map(pair => pair.join(',')).join(' '));
  const end = svg('circle'); end.setAttribute('cx', xy.at(-1)[0]); end.setAttribute('cy', xy.at(-1)[1]); end.setAttribute('r', 3.2);
  chart.append(line, end);
  const caption = h('figcaption', '', '机身前后倾角');
  caption.append(h('strong', '', number(Math.round(values.at(-1) * 10) / 10) + '°'));
  const axis = h('div', 'pitch-time');
  axis.append(h('span', '', seconds(first)), h('span', '', seconds(last)));
  figure.append(caption, chart, axis);
  return figure;
}

function evaluationOverview(report) {
  const result = evaluationSummary(report);
  if (!result) return [];
  const hero = h('div', 'evaluation-hero');
  hero.dataset.outcome = result.early ? 'early' : 'complete';
  const outcome = h('div', 'evaluation-outcome');
  const metric = h('p', 'simulation-duration', result.seconds);
  metric.append(h('span', '', '秒'));
  outcome.append(h('h3', '', '本次仿真运行时长'), metric, h('p', 'evaluation-verdict', result.outcome));
  hero.append(outcome);
  const plot = pitchFigure(report.evaluation);
  if (plot) hero.append(plot);
  const steps = h('div', 'evaluation-steps');
  const title = h('p', '', '评估控制步数');
  const count = h('strong', '', result.steps + ' / ' + result.planned);
  title.append(count); steps.append(title);
  const { controlSteps, requestedControlSteps } = report.evaluation;
  if (Number.isFinite(controlSteps) && controlSteps >= 0 && Number.isFinite(requestedControlSteps) && requestedControlSteps > 0) {
    const bar = h('div', 'evaluation-track'), fill = h('span');
    fill.style.width = Math.min(100, 100 * controlSteps / requestedControlSteps) + '%';
    bar.setAttribute('aria-hidden', 'true'); bar.append(fill); steps.append(bar);
  }
  hero.append(steps);
  const note = result.training !== null
    ? '这次短训练中，机器人在仿真环境里一共练习了 ' + result.training + ' 步。保存模型后，单独测试了它的平衡能力。'
    : '保存模型后，单独测试了它的平衡能力。';
  return [hero, h('p', 'training-context', note)];
}

function evaluationEvidence(report) {
  const train = report?.training, evaluation = report?.evaluation;
  if (!evaluation) return [];
  const results = [
    info('评估指标与终止条件', stats([
      ['终止原因', evaluation.terminationReason?.split('+').map(key => stopLabel[key] || key).join('、') || '未记录'],
      ['数值检查', evaluation.finite === true ? '全部为有限值' : evaluation.finite === false ? '出现非有限值' : '未记录'],
      ['最大水平位移', Number.isFinite(evaluation.maxXyDriftMm) ? number(evaluation.maxXyDriftMm) + ' mm' : '—'],
      ['俯仰角均方根（RMS）', Number.isFinite(evaluation.pitchRmsDegrees) ? number(evaluation.pitchRmsDegrees) + '°' : '—'],
      ['累计奖励', number(evaluation.totalReward)], ['并行评估环境', number(train?.evalEnvironments)],
      ['重载参数最大误差', errorValue(train?.restoreMaxAbsError)],
    ])),
  ];
  if (train?.validation) {
    const validation = train.validation;
    const formatter = [
      ['logitsRestoreMaxAbsError', '重载前后 logits 最大误差', errorValue],
      ['observationNormalizationMaxAbsError', '观测归一化最大误差', errorValue],
      ['numpyLogitsMaxAbsError', 'JAX / NumPy logits 最大误差', errorValue],
      ['numpyActionMaxAbsError', 'JAX / NumPy 动作最大误差', errorValue],
      ['skipLogitsMaxAbsDelta', '关闭跳连时 logits 最大变化', errorValue],
      ['skipGradientMaxAbsDelta', '关闭跳连时梯度最大变化', errorValue],
      ['trainedActorMaxAbsDelta', '训练前后 Actor 参数最大变化', errorValue],
      ['normalizerCount', '归一化样本数', number],
      ['probeCount', '校验观测数', number],
    ];
    const rows = formatter.flatMap(([field, label, format]) => Number.isFinite(validation[field]) ? [[label, format(validation[field])]] : []);
    if (rows.length) results.push(info('策略网络校验', stats(rows)));
  }
  const columns = evaluation.seriesColumns, series = evaluation.series;
  if (Array.isArray(columns) && Array.isArray(series) && series.length <= 601) {
    const plots = [['xyDriftMm', '水平位移（mm）'], ['pitchDegrees', '俯仰角（°）']].flatMap(([key, label]) => {
      const column = columns.indexOf(key);
      if (column < 0) return [];
      const chart = traceCurve(series, column, label);
      return chart ? [chart] : [];
    });
    if (plots.length) results.push(info('位移与俯仰曲线', ...plots));
  }
  results.push(info('文件路径与校验码', stats([
    ['检查点', evaluation.checkpoint || train?.checkpoint], ['重载检查点 SHA-256', evaluation.checkpointSha256 || train?.checkpointSha256],
    ...(evaluation.architectureSha256 ? [['策略结构 SHA-256', evaluation.architectureSha256]] : []),
    ...(train?.exportSha256 ? [['导出 SHA-256', train.exportSha256]] : []),
    ['闭环轨迹 SHA-256', evaluation.trajectorySha256],
  ])));
  return results;
}

async function api({ experimentId, body, signal } = {}) {
  const target = experimentId ? API + '?' + new URLSearchParams({ experimentId }) : API;
  const response = await fetch(target, {
    signal, cache: 'no-store', headers: body ? { 'Content-Type': 'application/json' } : {},
    method: body ? 'POST' : 'GET', body: body ? JSON.stringify(body) : undefined,
  });
  const data = await response.json().catch(() => null);
  if (!response.ok || data?.schemaVersion !== 1) {
    throw Object.assign(new Error(data?.error?.message || data?.error || '服务响应异常（HTTP ' + response.status + '）'), { status: response.status });
  }
  return data;
}

function startPage() {
  const $ = suffix => document.getElementById('legwheel-' + suffix);
  const reports = new Map();
  let template = null, templateError = '', recent = [], experiment = null, activeExperimentId = null, error = '';
  let request = null, poll = null, online = false, action = null, templateKey = null, recentKey = '';
  let networkKey = null, policyKey = '', policyModules = [], defaultPolicyModuleId = null, legacyCatalog = false;
  const initialQuery = new URL(location.href).searchParams;
  let experimentId = identifier(initialQuery.get('experimentId'));
  let draftPolicyId = initialQuery.get('policy') || null, explicitDraft = initialQuery.has('policy') || initialQuery.get('new') === '1';
  let draftPolicyFingerprint = initialQuery.get('policyFingerprint');
  let flowKey = '', pendingAnchor = location.hash, firstReadPending = true;
  const canPick = 'webkitdirectory' in $('files');
  let workflowMessage = '';
  const flowCards = Object.fromEntries(stageIds.filter(key => key !== 'import').map(key => [key, document.getElementById('flow-' + key)]));
  const flowButtons = [...document.querySelectorAll('[data-flow-step]')];
  const editor = createPolicyEditor({ root: $('editor'), openButton: $('edit-policy'), onSave: saveEditorPolicy });
  const drive = createLegwheelDrive({ root: $('drive') });

  function selectExperiment(nextId, { recoverDraft = false, closeEditorLink = false } = {}) {
    experimentId = nextId;
    const url = new URL(location.href);
    if (nextId) {
      url.searchParams.set('experimentId', nextId);
      url.searchParams.delete('new');
      if (recoverDraft && draftPolicyId) url.searchParams.set('policy', draftPolicyId);
      else url.searchParams.delete('policy');
    } else {
      url.searchParams.delete('experimentId');
      if (explicitDraft) url.searchParams.set('new', '1');
      if (explicitDraft) url.searchParams.set('policy', draftPolicyId || defaultPolicyModuleId || '');
      else url.searchParams.delete('policy');
    }
    if ((!nextId || recoverDraft) && draftPolicyFingerprint) url.searchParams.set('policyFingerprint', draftPolicyFingerprint);
    else url.searchParams.delete('policyFingerprint');
    if (closeEditorLink && url.hash === '#policy-editor') { url.hash = ''; pendingAnchor = ''; }
    history.replaceState(null, '', url.pathname + url.search + url.hash);
  }
  function openFlow(key, scroll = false) {
    key = primaryStep(key);
    if (!flowCards[key]) return;
    for (const [name, card] of Object.entries(flowCards)) {
      card.hidden = name !== key; card.open = name === key;
    }
    for (const button of flowButtons) button.setAttribute('aria-expanded', String(button.dataset.flowStep === key));
    if (scroll) {
      flowCards[key].querySelector('summary').focus({ preventScroll: true });
      flowCards[key].scrollIntoView({ block: 'nearest' });
    }
  }
  function renderWorkflow(flow) {
    $('loading-record').hidden = !firstReadPending;
    $('workflow').hidden = firstReadPending;
    if (firstReadPending) return;
    const labels = { ...statusLabel, idle: '未开始', ready: '下一步', unavailable: '未报告' };
    const active = primaryStep(flow.current);
    for (const button of flowButtons) {
      const key = button.dataset.flowStep;
      button.disabled = !flow.current;
      const status = key === 'setup' && flow.current !== 'setup' && flow.statuses.setup === 'succeeded'
        ? (flow.statuses.import === 'idle' ? 'ready' : flow.statuses.import) : flow.statuses[key];
      button.dataset.status = status;
      const done = { setup: '已选定', verify: '已通过', train: '已保存', evaluation: '已有结果' };
      button.querySelector('span').textContent = status === 'succeeded' ? done[key] : labels[status] || '—';
      if (key === active) button.setAttribute('aria-current', 'step');
      else button.removeAttribute('aria-current');
    }
    for (const [key, card] of Object.entries(flowCards)) card.dataset.current = String(key === active);
    for (const key of ['setup', 'evaluation']) {
      const status = key === 'setup' && flow.statuses.setup === 'succeeded' ? flow.statuses.import : flow.statuses[key];
      $(key + '-status').dataset.status = status;
      $(key + '-status').textContent = labels[status] || '—';
    }
    const key = (experimentId || 'draft') + '/' + (flow.current || 'loading');
    if (!flow.current) {
      for (const card of Object.values(flowCards)) { card.open = false; card.hidden = true; }
      for (const button of flowButtons) button.setAttribute('aria-expanded', 'false');
      return;
    }
    if (key === flowKey && !pendingAnchor) return;
    flowKey = key;
    const anchor = pendingAnchor;
    pendingAnchor = '';
    if (anchor === '#network' || anchor === '#policy-editor') {
      openFlow('setup');
      if (anchor === '#network') {
        document.getElementById('network').open = true;
        requestAnimationFrame(() => document.getElementById('network').scrollIntoView({ block: 'start' }));
      }
    } else if (anchor === '#legwheel-train-results') {
      openFlow('evaluation');
      requestAnimationFrame(() => flowCards.evaluation.scrollIntoView({ block: 'start' }));
    } else if (anchor === '#legwheel-drive') {
      openFlow('evaluation');
      requestAnimationFrame(() => $('drive').scrollIntoView({ block: 'start' }));
    } else openFlow(flow.current);
  }
  function shownPolicy() {
    return resolvePolicySelection(policyModules, defaultPolicyModuleId, {
      experimentId, draftId: draftPolicyId, expectedFingerprint: draftPolicyFingerprint,
      experiment: legacyCatalog && experiment && !experiment.policyModule ? { policyModule: policyModules[0] } : experiment,
    });
  }
  function updateCatalog(data) {
    legacyCatalog = !Array.isArray(data.policyModules);
    policyModules = legacyCatalog
      ? [{ id: 'original', label: '原版策略', source: 'original', exportSupported: true }]
      : data.policyModules.filter(item => policyIdentifier(item?.id));
    defaultPolicyModuleId = legacyCatalog ? 'original' : policyIdentifier(data.defaultPolicyModuleId);
  }
  function renderPolicySelection(selection) {
    const { scope, module } = selection;
    const saved = scope === 'saved';
    const options = policyModules.map(item => [item.id, item.label || item.id]);
    if (module && !options.some(([id]) => id === module.id)) options.push([module.id, module.label || module.id]);
    const signature = JSON.stringify(options);
    if (signature !== policyKey) {
      policyKey = signature;
      const placeholder = h('option', '', '请选择策略模块');
      placeholder.value = ''; placeholder.disabled = true;
      $('policy-module').replaceChildren(placeholder, ...options.map(([id, label]) => {
        const option = h('option', '', label); option.value = id; return option;
      }));
    }
    $('policy-module').value = module?.id || '';
    $('policy-module').disabled = saved || !online || Boolean(action);
    document.getElementById('policy-picker').hidden = !options.length;
    const capability = module?.exportSupported === false ? 'ESP32 导出暂不可用'
      : module?.exportSupported === true ? '支持 ESP32 导出' : '';
    const caption = module ? [saved ? '本次实验使用的策略版本已保存。' : '', capability].filter(Boolean).join(' ')
      : !online ? '正在读取策略模块。' : saved ? '此实验的策略信息暂不可用。'
        : draftPolicyFingerprint ? '此链接绑定的策略版本已不可用。可重新选择当前已登记版本。' : '所选策略模块不可用。';
    $('policy-context').textContent = caption;
  }
  function renderStage(key, pending, defaultDetail) {
    const value = experiment?.stages?.[key];
    const status = value?.status || 'idle', statusNode = $(key + '-status');
    if (statusNode) {
      statusNode.dataset.status = status;
      statusNode.textContent = statusLabel[status] || status;
    }
    const progress = value?.progress;
    const phase = typeof progress === 'string' ? progress : progress?.phase || progress?.stage || value?.phase;
    const stageDetail = progressLabel[phase] || pending;
    const count = Number.isFinite(progress?.steps) ? ' · ' + number(progress.steps) + ' 步' : '';
    $(key + '-detail').textContent = value?.error || (status === 'running' ? stageDetail + count : defaultDetail);
  }
  function renderReport(results, value, build) {
    const signature = JSON.stringify(value || null);
    if (reports.get(results) === signature) return;
    reports.set(results, signature);
    const content = build(value), node = $(results);
    node.replaceChildren(...content); node.hidden = !content.length;
  }
  function render() {
    const otherExperiment = activeExperimentId && activeExperimentId !== experimentId;
    const selection = shownPolicy(), module = selection.module;
    const registeredPolicy = ['registered', 'user'].includes(module?.source);
    renderPolicySelection(selection);
    const flow = experimentFlow({ experimentId, experiment });
    renderWorkflow(flow);
    $('title').textContent = experiment ? (module?.label || '腿轮策略实验') : experimentId ? '实验记录'
      : firstReadPending && !explicitDraft ? '腿轮策略实验' : '新建策略实验';
    $('start-new').hidden = firstReadPending || !experimentId;
    $('record').hidden = firstReadPending;
    $('connection').dataset.online = String(online);
    $('connection').textContent = online ? '已连接' : error ? '连接未确认' : '正在连接';
    $('template-state').textContent = template
      ? 'LegWheel 原版机器人模型 · ' + (template.files?.length ?? 0) + ' 个文件'
      : templateError || '等待内置原版模板。';
    $('folder-note').textContent = !canPick ? '此浏览器不支持目录选择。可采用内置资产。'
      : '也可选择本机原版 assets 文件夹。浏览器会逐份核对文件，再使用服务器上相同的模型创建实验。';
    const setupAvailable = online && template && module && selection.scope === 'draft' && !action;
    $('freeze-note').textContent = selection.scope === 'saved'
      ? '这份实验保留了创建时的模型和策略版本。复制策略即可另做实验。'
      : '创建实验会保存模型来源、传感器和动作定义，以及所选策略的版本。';
    $('source-actions').hidden = selection.scope !== 'draft';
    $('use-builtin').disabled = !setupAvailable || Boolean(activeExperimentId);
    $('folder').disabled = $('use-builtin').disabled || !canPick;
    $('folder-note').hidden = selection.scope !== 'draft';
    $('folder').hidden = selection.scope !== 'draft';
    $('import-detail').hidden = !experiment;
    const importFailed = statusOf(experiment, 'import') === 'failed';
    const retryBuiltin = importFailed && experiment.source === 'builtin';
    $('retry-import').hidden = !retryBuiltin;
    $('retry-import').disabled = !retryBuiltin || !online || !module || Boolean(action || activeExperimentId);
    const retryLocal = importFailed && experiment.source === 'local';
    $('retry-local').hidden = !retryLocal;
    $('retry-local').disabled = !retryLocal || !online || !module || Boolean(action || activeExperimentId);
    $('author').disabled = !online || experiment?.canVerify !== true || Boolean(action || otherExperiment);
    $('train').disabled = !online || experiment?.canTrain !== true || Boolean(action || otherExperiment);
    $('author').hidden = statusOf(experiment, 'verify') === 'succeeded';
    $('train').hidden = flow.statuses.train === 'succeeded';
    $('author').textContent = statusOf(experiment, 'verify') === 'failed' ? '重新检查' : '开始检查';
    $('train').textContent = statusOf(experiment, 'train') === 'failed' ? '重试短训' : '开始短训';
    $('refresh').disabled = Boolean(action);
    const workflowFailed = experiment?.runToEvaluation === true
      && ['import', 'verify', 'train'].some(stage => statusOf(experiment, stage) === 'failed');
    const progressNote = workflowFailed ? '实验已暂停。打开失败的步骤可查看原因并重试。'
        : experiment?.runToEvaluation && running(experiment) ? '自动实验正在运行，关闭页面后仍会继续。' : '';
    const feedback = error || progressNote || workflowMessage || (otherExperiment ? '另一份原版实验正在进行。可通过实验记录查看。' : '');
    $('feedback').hidden = !feedback;
    $('feedback').textContent = feedback;
    $('record').textContent = experiment ? [sourceName(experiment.source), '实验 ' + experimentId?.slice(0, 8)].join(' · ')
      : experimentId ? '实验 ' + experimentId.slice(0, 8) : '选择策略和模型后，就可以开始检查仿真。';
    const imported = experiment?.stages?.import?.report;
    const displayedTemplate = imported?.interface ? imported : template;
    editor.update({
      module: module?.actor ? module : policyModules.find(item => item.actor),
      modelInterface: displayedTemplate?.interface,
      allowed: online && !action && !legacyCatalog,
      canTrain: Boolean(template && !activeExperimentId && !running(experiment)),
      autoOpen: online && location.hash === '#policy-editor' && Boolean(module || !draftPolicyId),
    });
    const identity = displayedTemplate?.assetDigest || '';
    if (document.getElementById('model-interface').open && identity !== templateKey) {
      templateKey = identity;
      $('interface').replaceChildren(...(displayedTemplate ? interfaceDetails(displayedTemplate) : []));
      $('interface-state').hidden = Boolean(displayedTemplate);
    }
    // Earlier experiments predate the diagram. Only attach the installed policy
    // description if the saved plant and its observation/action source match.
    const matching = template && displayedTemplate && displayedTemplate.templateId === template.templateId
      && identity === template.assetDigest && sameInterfaceSources(displayedTemplate.interfaceSources, template.interfaceSources);
    const originalNetwork = module?.source === 'original' && matching ? template.network : null;
    const network = registeredPolicy && module.actor && displayedTemplate?.interface
      ? { schemaVersion: 1, actor: module.actor, critic: module.critic || (matching ? template.network?.critic : null) }
      : originalNetwork;
    const networkError = !online ? '正在读取网络结构…'
      : !module ? '没有可显示的策略结构。'
        : template?.networkError || '当前模型缺少经过核验的网络结构。';
    const signature = JSON.stringify(network ? [identity, module?.id, module?.fingerprint, network] : [networkError]);
    if (document.getElementById('network').open && signature !== networkKey) {
      networkKey = signature;
      $('network').replaceChildren(network
        ? createNetworkFigure(network, displayedTemplate.interface)
        : h('p', 'muted', networkError));
    }
    const list = recent.map(item => [identifier(item.experimentId || item.id), item.source, item.createdAt, item.policyModule?.label]).filter(([id]) => id);
    const key = JSON.stringify(list);
    if (key !== recentKey) {
      recentKey = key;
      const draft = h('option', '', '新实验草稿'); draft.value = '';
      $('experiments').replaceChildren(draft, ...list.map(([id, source, created, policyLabel]) => {
        const time = new Date(created);
        const label = Number.isFinite(time.valueOf()) ? time.toLocaleString('zh-CN', {month: 'numeric', day: 'numeric', hour: '2-digit', minute: '2-digit', hour12: false, timeZone: 'Asia/Hong_Kong' }) : id.slice(0, 8);
        const option = h('option', '', [policyLabel || '腿轮实验', label, sourceName(source)].filter(Boolean).join(' · ')); option.value = id;
        return option;
      }));
    }
    document.getElementById('experiment-picker').hidden = !list.length;
    $('experiments').value = experimentId || '';
    $('experiments').disabled = Boolean(action);
    renderStage('import', '正在核对原版模板', experiment?.assetDigest
      ? '已核验资产摘要 ' + experiment.assetDigest.slice(0, 12) : '校验 XML、网格与原版传感器、执行器接口。');
    renderStage('verify', '正在运行作者策略',
      '用原作者训练好的模型做六段动作，检查仿真是否与原版一致。通过时，每个控制步都匹配，且没有失败或摔倒重置。'
        + (registeredPolicy ? '下一步训练使用你选择的策略。' : ''));
    const trained = statusOf(experiment, 'train') === 'succeeded';
    const trainDescription = trained ? '这次训练已结束，模型已保存。'
      : '从零开始短训练，保存模型后会自动测试它能保持平衡多久。';
    renderStage('train', '正在训练并保存模型', trainDescription);
    if (flow.statuses.train === 'succeeded' && flow.statuses.evaluation === 'running') {
      $('train-status').dataset.status = 'succeeded';
      $('train-status').textContent = '已保存';
      $('train-detail').textContent = '检查点已进入重载验证。完成后可在这里查看保存记录。';
    }
    const phase = experiment?.stages?.train?.progress?.stage;
    $('evaluation-detail').textContent = flow.statuses.evaluation === 'running'
      ? progressLabel[phase] || '服务端正在运行重载评估。'
      : flow.statuses.evaluation === 'unavailable' ? '本次实验已结束，服务端尚未报告闭环数据。'
        : flow.statuses.evaluation === 'succeeded' ? '' : '保存后先核对重载一致性，再用重载权重看实际控制步数、终止原因和位移。';
    $('evaluation-detail').hidden = !($('evaluation-detail').textContent);
    const report = experiment?.stages?.train?.report;
    $('train-results').hidden = !report?.evaluation;
    drive.update(experiment, { connected: online });
    const samePolicyAvailable = module && policyModules.some(item => item.id === module.id && item.fingerprint === module.fingerprint);
    const nextLink = $('next-experiment');
    if (samePolicyAvailable) nextLink.href = draftLink(module);
    else nextLink.removeAttribute('href');
    nextLink.setAttribute('aria-disabled', String(!samePolicyAvailable));
    nextLink.title = samePolicyAvailable ? '' : '当前登记中没有此实验冻结的策略版本。';
    renderReport('author-results', experiment?.stages?.verify?.report, authorResults);
    renderReport('checkpoint-results', report, checkpointResults);
    renderReport('evaluation-overview', report, evaluationOverview);
    renderReport('evaluation-evidence', report, evaluationEvidence);
  }
  function schedulePoll() {
    clearTimeout(poll);
    if (!document.hidden && !action && (activeExperimentId || running(experiment))) poll = setTimeout(refresh, 1000);
  }
  async function refresh() {
    if (document.hidden || action) return;
    clearTimeout(poll); request?.abort();
    const current = new AbortController(); request = current;
    const { signal } = current;
    try {
      let data = await api({ experimentId, signal });
      signal.throwIfAborted();
      recent = Array.isArray(data.experiments) ? data.experiments : recent;
      if (!experimentId && !explicitDraft && identifier(recent[0]?.experimentId || recent[0]?.id)) {
        selectExperiment(recent[0].experimentId || recent[0].id);
        data = await api({ experimentId, signal });
        signal.throwIfAborted();
      }
      template = data.template || null;
      templateError = data.templateError || '';
      updateCatalog(data);
      experiment = data.experiment || null;
      activeExperimentId = identifier(data.activeExperimentId);
      online = true; error = '';
    } catch (failure) {
      if (signal.aborted) return;
      online = false; error = '状态读取失败：' + failure.message;
      if (failure.status === 404 && experimentId) {
        workflowMessage ||= '未找到这条实验记录，已打开新实验草稿。';
        experiment = null; explicitDraft = true; selectExperiment(null);
        void refresh();
      }
    } finally {
      if (request === current && !signal.aborted) {
        firstReadPending = false; render(); schedulePoll();
      }
    }
  }
  async function mutate(name, body) {
    if (action || !online) return;
    request?.abort(); clearTimeout(poll); action = name; error = ''; render();
    try {
      const result = await api({ body });
      const next = identifier(result.experiment?.experimentId || result.experiment?.id);
      if (next) selectExperiment(next);
      if (result.experiment) experiment = result.experiment;
      $('source-feedback').textContent = '';
      render();
    } catch (failure) {
      if (name === 'import' && !failure.status) {
        // A transport failure can occur after the server has accepted this import.
        selectExperiment(body.requestId);
        experiment = null;
      }
      error = '请求未确认：' + failure.message + '。可刷新状态核对。';
    }
    finally {
      action = null; render(); schedulePoll();
    }
    if (!error) void refresh();
  }
  function importAsset(source, files) {
    const { scope, module } = shownPolicy();
    if (scope !== 'draft' || !module) return;
    const requestId = requestIdentifier();
    const selection = legacyCatalog ? {} : { policyModuleId: module.id,
      ...(/^[0-9a-f]{64}$/.test(module.fingerprint) ? { policyModuleFingerprint: module.fingerprint } : {}) };
    return mutate('import', { action: 'import', source, requestId, ...selection, ...(files ? { files } : {}) });
  }
  async function saveEditorPolicy(declaration, { train }) {
    if (!online || action || legacyCatalog) throw new Error('当前服务暂不能保存策略模块。');
    if (train && (activeExperimentId || running(experiment))) throw new Error('已有实验在运行，可以先保存模块。');
    request?.abort(); clearTimeout(poll); action = 'savePolicy'; error = ''; workflowMessage = ''; render();
    try {
      const result = await api({ body: { action: 'savePolicy', declaration } });
      const module = result.policyModule;
      if (module?.id !== declaration.id) throw new Error('保存回执与草稿身份不一致。请刷新后核对。');
      updateCatalog(result);
      draftPolicyId = module.id; draftPolicyFingerprint = module.fingerprint || null;
      explicitDraft = true; experiment = null; selectExperiment(null, { closeEditorLink: true });
      workflowMessage = '新模块「' + module.label + '」已保存。';
      if (!train) return;
      const requestId = requestIdentifier();
      selectExperiment(requestId, { recoverDraft: true });
      try {
        const created = await api({ body: { action: 'import', source: 'builtin', requestId, policyModuleId: module.id,
          runToEvaluation: true,
          ...(module.fingerprint ? { policyModuleFingerprint: module.fingerprint } : {}) } });
        if (identifier(created.experiment?.id) !== requestId) throw new Error('未确认新实验的创建回执。');
        selectExperiment(requestId); experiment = created.experiment;
        workflowMessage = '新模块已保存，已提交实验。';
      } catch (failure) {
        if (failure.status >= 400) selectExperiment(null);
        workflowMessage = '新模块已保存。实验建立未确认：' + failure.message + '。可刷新状态或手动接续。';
      }
    } finally {
      action = null; render(); void refresh();
    }
  }
  $('refresh').addEventListener('click', () => refresh());
  $('review-training').addEventListener('click', () => openFlow('train', true));
  for (const button of flowButtons) {
    button.addEventListener('click', () => {
      openFlow(button.dataset.flowStep, true);
    });
    const card = flowCards[button.dataset.flowStep];
    card.addEventListener('toggle', () => button.setAttribute('aria-expanded', String(card.open && !card.hidden)));
  }
  for (const id of ['network', 'model-interface']) {
    const disclosure = document.getElementById(id);
    disclosure.addEventListener('toggle', () => { if (disclosure.open) render(); });
  }
  flowCards.evaluation.addEventListener('toggle', () => { if (!flowCards.evaluation.open) drive.close(); });
  window.addEventListener('hashchange', () => { pendingAnchor = location.hash; render(); });
  $('use-builtin').addEventListener('click', () => importAsset('builtin'));
  $('folder').addEventListener('click', () => $('files').click());
  $('files').addEventListener('change', async () => {
    const files = [...$('files').files]; $('files').value = '';
    if (!files.length || !template || action || !online || experimentId) return;
    action = 'checking'; request?.abort(); clearTimeout(poll); render();
    let verified;
    try {
      verified = await checkLocalAssets(template.files, files, {
        onFile: (path, index, total) => { $('source-feedback').textContent = '核验 ' + (index + 1) + ' / ' + total + ' · ' + path; },
      });
      $('source-feedback').textContent = '文件哈希已匹配原版。正在建立实验。';
    } catch (failure) { $('source-feedback').textContent = failure.message; }
    finally { action = null; render(); schedulePoll(); }
    if (verified) void importAsset('local', verified);
  });
  $('experiments').addEventListener('change', () => {
    const id = identifier($('experiments').value);
    if (id === experimentId) return;
    location.assign(id ? '/legwheel?' + new URLSearchParams({ experimentId: id }) : draftLink());
  });
  $('policy-module').addEventListener('change', () => {
    const id = policyIdentifier($('policy-module').value);
    if (experimentId || !policyModules.some(module => module.id === id)) return;
    draftPolicyId = id; draftPolicyFingerprint = null; explicitDraft = true;
    selectExperiment(null);
    render();
  });
  $('author').addEventListener('click', () => mutate('verify', { action: 'verify', experimentId }));
  $('train').addEventListener('click', () => mutate('train', { action: 'train', experimentId }));
  $('retry-import').addEventListener('click', () => {
    const module = shownPolicy().module;
    if (!module || experiment?.source !== 'builtin' || statusOf(experiment, 'import') !== 'failed') return;
    void mutate('import', { action: 'import', source: 'builtin', requestId: experimentId,
      ...(experiment.runToEvaluation === true ? { runToEvaluation: true } : {}),
      ...(legacyCatalog ? {} : { policyModuleId: module.id, ...(module.fingerprint ? { policyModuleFingerprint: module.fingerprint } : {}) }) });
  });
  $('retry-local').addEventListener('click', () => {
    if (!$('retry-local').disabled) location.assign(draftLink(shownPolicy().module));
  });
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) { request?.abort(); clearTimeout(poll); }
    else void refresh();
  });
  window.addEventListener('pageshow', event => {
    if (event.persisted) { render(); void refresh(); }
  });
  render(); void refresh();
}

if (typeof document === 'object') startPage();
