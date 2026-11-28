const API = '/api/workbench/v1/comparison';
const STRIDE = 87;
const MAX_FRAMES = 6001;
const metrics = [
  ['survivalSeconds', '存活时长', 's', 1, 2],
  ['last10sDriftM', '末段 10 秒位移', 'mm', 1000, 3],
  ['pitchRmsRad', '俯仰 RMS', '°', 180 / Math.PI, 3],
  ['qualified1cmSeconds', '1 cm 综合合格时间', 's', 1, 2],
];
const partitions = [['primary', '主要初态'], ['heldout', '预留初态']];
const h = (tag, className = '', text) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
};
const button = (text, className = 'quiet-button') => {
  const node = h('button', className, text);
  node.type = 'button';
  return node;
};

export function comparisonValue(value, metric, delta = false) {
  if (!Number.isFinite(value)) return '—';
  const [, , unit, scale, digits] = metrics.find(([key]) => key === metric);
  const scaled = value * scale;
  const rounded = Math.abs(scaled) < .5 * 10 ** -digits ? 0 : scaled;
  return (delta && rounded > 0 ? '+' : '') + rounded.toFixed(digits) + ' ' + unit;
}

function decodeLane(lane) {
  const length = lane.frameCount * STRIDE * Float32Array.BYTES_PER_ELEMENT;
  if (lane.frameStride !== STRIDE || !Number.isSafeInteger(lane.frameCount) || lane.frameCount < 1 || lane.frameCount > MAX_FRAMES
      || typeof lane.frames !== 'string' || lane.frames.length !== 4 * Math.ceil(length / 3)) {
    throw new Error('轨迹长度与元数据不一致。');
  }
  const bytes = typeof Uint8Array.fromBase64 === 'function'
    ? Uint8Array.fromBase64(lane.frames) : Uint8Array.from(atob(lane.frames), char => char.charCodeAt(0));
  if (bytes.byteLength !== length) throw new Error('轨迹长度与元数据不一致。');
  const binary = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const frames = new Float32Array(length / 4);
  for (let index = 0; index < frames.length; index++) {
    const value = binary.getFloat32(index * 4, true);
    if (!Number.isFinite(value)) throw new Error('轨迹包含无效坐标。');
    frames[index] = value;
  }
  for (let index = 0; index < frames.length; index += STRIDE) {
    if (frames[index] < 0 || frames[index + 1] < 0 || (index > 0 && frames[index] <= frames[index - STRIDE])) {
      throw new Error('轨迹时间或位移超出范围。');
    }
  }
  return { frames, frameCount: lane.frameCount, endTime: frames.at(-STRIDE) };
}

export function decodeComparisonReplay(data, caseId) {
  if (data?.schemaVersion !== 1 || data.caseId !== caseId || !Number.isFinite(data.sampleHz) || data.sampleHz <= 0
      || !Array.isArray(data.cameraTarget) || data.cameraTarget.length !== 3 || !data.cameraTarget.every(Number.isFinite)
      || !Array.isArray(data.lanes) || data.lanes.length !== 2) throw new Error('初态回放资料不匹配。');
  const lanes = ['mature', 'weak'].map(id => data.lanes.find(lane => lane?.policyId === id));
  if (lanes.some(lane => !lane)) throw new Error('初态回放缺少对照或候选轨迹。');
  const decoded = lanes.map(decodeLane);
  const endTime = Math.max(...decoded.map(lane => lane.endTime));
  if (!Number.isFinite(data.durationSeconds) || data.durationSeconds < 0 || Math.abs(data.durationSeconds - endTime) > 0.002) {
    throw new Error('回放总时长与轨迹不一致。');
  }
  return { duration: data.durationSeconds, sampleHz: data.sampleHz, lanes: decoded, cameraTarget: data.cameraTarget };
}

export function frameAtTime(lane, time) {
  let low = 0, high = lane.frameCount;
  while (low + 1 < high) {
    const mid = (low + high) >> 1;
    if (lane.frames[mid * STRIDE] <= time + 0.00001) low = mid;
    else high = mid;
  }
  return low * STRIDE;
}

function modelText(model, candidate) {
  const labels = [
    Number.isInteger(model?.seed) && 'seed ' + model.seed,
    Number.isFinite(model?.trainingSteps) && (candidate ? '本阶段新增 ' : '检查点 ')
      + model.trainingSteps.toLocaleString('zh-CN') + ' 步',
  ].filter(Boolean);
  return labels.join(' · ');
}

function reportValue(item, key, column) {
  if (column !== 'delta') return item[column]?.[key];
  const explicit = item.delta?.[key];
  if (Number.isFinite(explicit)) return explicit;
  const baseline = item.baseline?.[key], candidate = item.candidate?.[key];
  return Number.isFinite(baseline) && Number.isFinite(candidate) ? candidate - baseline : null;
}

function termination(summary) {
  const status = summary?.termination;
  if (!status) return '终止状态未报告';
  if (status === 'time_limit' || status.reason === 'time_limit' || status.truncated === true) return '到达评价时限';
  if (typeof status === 'string') return '提前终止 · ' + status;
  if (typeof status.reason === 'string') return '提前终止 · ' + status.reason;
  return status.terminated === true ? '提前终止' : '终止状态未报告';
}

function compareTable(item, definitions) {
  const wrap = h('div', 'comparison-table-scroll'), table = h('table', 'comparison-table');
  wrap.setAttribute('role', 'region');
  wrap.setAttribute('aria-label', '所选初态的模型对比');
  wrap.tabIndex = 0;
  const head = h('thead'), labels = h('tr');
  for (const label of ['指标', '基线', '候选', '差值']) {
    const cell = h('th', '', label); cell.scope = 'col'; labels.append(cell);
  }
  head.append(labels);
  const body = h('tbody');
  for (const [key, label] of metrics) {
    const row = h('tr'), cell = h('th', '', label); cell.scope = 'row'; row.append(cell);
    if (typeof definitions?.[key] === 'string') cell.title = definitions[key];
    for (const column of ['baseline', 'candidate', 'delta']) {
      row.append(h('td', '', comparisonValue(reportValue(item, key, column), key, column === 'delta')));
    }
    body.append(row);
  }
  table.append(head, body); wrap.append(table);
  return wrap;
}

export function createComparisonView({ root, read }) {
  let active = false, report = null, selected = null, scene = null, replay = null;
  let controller = null, animation = null, playing = false, startedAt = 0, startedFrom = 0, currentTime = 0;
  let plotObserver = null;
  const page = h('div', 'comparison-page'), top = h('header', 'comparison-header');
  const title = h('h1', '', '已有模型比较'), archive = h('a', 'quiet-button comparison-download', '下载原始轨迹');
  const purpose = h('p', 'caption comparison-purpose');
  archive.hidden = true; archive.download = '';
  top.append(title, archive);
  const status = h('p', 'caption comparison-status'), retry = button('重试', 'button');
  status.setAttribute('role', 'status'); retry.hidden = true;
  const layout = h('div', 'comparison-layout'); layout.hidden = true;
  const cases = h('aside', 'comparison-cases'), main = h('article', 'comparison-details');
  cases.setAttribute('aria-label', '初态列表'); layout.append(cases, main);
  const caseTitle = h('h2'), caseNote = h('p', 'caption'), table = h('div');
  const panels = h('div', 'comparison-panels');
  const lanes = ['基线', '候选'].map(label => {
    const panel = h('section', 'comparison-lane'), name = h('h3', '', label), meta = h('p', 'caption');
    const preview = h('div', 'comparison-canvas'), figureNote = h('p', 'caption comparison-figure-note');
    const measures = h('p', 'comparison-frame-value'), end = h('p', 'caption');
    panel.append(name, meta, preview, measures, end);
    preview.append(figureNote); panels.append(panel);
    return { label, name, meta, preview, figureNote, measures, end, renderer: null, canvas: null, frame: -1 };
  });
  const player = h('div', 'comparison-player'), play = button('播放', 'button'), restart = button('重播');
  const seek = h('input'), time = h('output', 'comparison-time');
  seek.type = 'range'; seek.min = '0'; seek.max = '0'; seek.step = '0.01'; seek.value = '0';
  seek.setAttribute('aria-label', '同步回放时间（秒）');
  player.append(play, restart, seek, time);
  const chartRegion = h('div', 'comparison-chart-region'), chart = h('canvas', 'comparison-chart');
  const marker = h('div', 'comparison-chart-cursor'), heightLabel = h('span');
  chart.setAttribute('role', 'img'); chart.setAttribute('aria-label', '两策略相对起点的水平位移时间序列，实线为基线，虚线为候选');
  chartRegion.append(h('p', 'caption', '水平位移（mm） · 实线基线 / 虚线候选'), heightLabel, chart, marker);
  const replayStatus = h('p', 'caption comparison-status'), retryReplay = button('重试回放');
  replayStatus.setAttribute('role', 'status'); retryReplay.hidden = true;
  const method = h('p', 'caption comparison-method');
  const metricDefinitions = h('details', 'comparison-metric-definitions');
  const definitionList = h('dl');
  metricDefinitions.hidden = true;
  metricDefinitions.append(h('summary', '', '指标口径'), definitionList);
  main.append(caseTitle, caseNote, panels, player, replayStatus, retryReplay, chartRegion, table, method, metricDefinitions);
  page.append(top, purpose, status, retry, layout); root.append(page);

  function pause() {
    if (animation !== null) cancelAnimationFrame(animation);
    animation = null;
    playing = false;
    play.textContent = '播放';
  }
  function releaseRenderer(lane) {
    lane.renderer?.dispose();
    lane.renderer = null;
    lane.canvas?.remove();
    lane.canvas = null;
  }
  function showFallback(lane) {
    releaseRenderer(lane);
    lane.figureNote.hidden = false; lane.figureNote.textContent = '3D 不可用，可查看轨迹和数值。';
  }
  function stopReplay() {
    pause();
    plotObserver?.disconnect(); plotObserver = null;
    for (const lane of lanes) {
      releaseRenderer(lane); lane.frame = -1; lane.measures.textContent = '';
    }
    replay = null; currentTime = 0;
    seek.disabled = play.disabled = restart.disabled = true;
    chartRegion.hidden = true;
    seek.value = '0'; time.textContent = '—';
  }
  function showFrame(target, force = false) {
    if (!replay) return;
    currentTime = Math.max(0, Math.min(replay.duration, target));
    seek.value = String(currentTime);
    time.textContent = currentTime.toFixed(2) + ' / ' + replay.duration.toFixed(2) + ' s';
    marker.style.left = (replay.duration > 0 ? currentTime / replay.duration * 100 : 0) + '%';
    for (const [index, lane] of lanes.entries()) {
      const source = replay.lanes[index], offset = frameAtTime(source, currentTime);
      if (offset !== lane.frame || force) {
        lane.frame = offset;
        const { frames } = source;
        lane.measures.textContent = '位移 ' + (frames[offset + 1] * 1000).toFixed(3) + ' mm · 俯仰 ' + frames[offset + 2].toFixed(3) + '°';
        try { lane.renderer?.draw(frames.subarray(offset + 3, offset + STRIDE)); }
        catch { showFallback(lane); }
      }
      const label = termination(index ? selected.candidate : selected.baseline);
      const next = currentTime + .00001 >= source.endTime ? '已结束 · ' + label : label;
      if (lane.end.textContent !== next) lane.end.textContent = next;
    }
  }
  function tick(now) {
    if (!active || !playing || !replay) return;
    showFrame(startedFrom + (now - startedAt) / 1000);
    if (currentTime >= replay.duration) pause();
    else animation = requestAnimationFrame(tick);
  }
  function start() {
    if (!replay || replay.duration <= 0 || document.hidden) return;
    if (currentTime >= replay.duration) showFrame(0);
    startedFrom = currentTime; startedAt = performance.now(); playing = true;
    play.textContent = '暂停'; animation = requestAnimationFrame(tick);
  }
  function drawChart() {
    if (!active || !replay) return;
    const context = chart.getContext('2d');
    if (!context) return;
    const width = Math.max(1, Math.round(chart.clientWidth));
    const height = Math.max(1, Math.round(chart.clientHeight));
    chart.width = width; chart.height = height;
    let maximum = .001;
    for (const { frames } of replay.lanes) for (let index = 1; index < frames.length; index += STRIDE) maximum = Math.max(maximum, frames[index]);
    heightLabel.textContent = (maximum * 1000).toFixed(1);
    for (const [index, { frames, frameCount }] of replay.lanes.entries()) {
      context.strokeStyle = index ? '#f0f0f0' : '#999';
      context.setLineDash(index ? [4, 3] : []);
      context.beginPath();
      const step = Math.max(1, Math.ceil(frameCount / Math.max(width, 80)));
      const plot = frame => {
        const offset = frame * STRIDE, x = replay.duration ? (width - 1) * frames[offset] / replay.duration : 0;
        const y = height - 2 - (height - 4) * frames[offset + 1] / maximum;
        if (frame === 0) context.moveTo(x, y);
        else context.lineTo(x, y);
      };
      for (let frame = 0; frame < frameCount; frame += step) plot(frame);
      plot(frameCount - 1);
      context.stroke();
    }
  }
  function renderCases() {
    const focusId = cases.contains(document.activeElement) ? document.activeElement.dataset.caseId : null;
    const sections = [];
    for (const [partition, label] of partitions) {
      const part = h('section', 'comparison-partition');
      part.append(h('h2', '', label));
      for (const item of report.cases.filter(row => row.partition === partition)) {
        const option = button('', 'comparison-case');
        option.dataset.caseId = item.id;
        option.setAttribute('aria-pressed', String(selected?.id === item.id));
        const heading = h('strong', '', item.label);
        if (item.id === report.worstCaseId) heading.append(h('span', 'comparison-worst', '最差'));
        const drift = '位移 ' + comparisonValue(item.baseline?.last10sDriftM, 'last10sDriftM')
          + ' → ' + comparisonValue(item.candidate?.last10sDriftM, 'last10sDriftM');
        option.append(heading, h('span', 'caption', drift), h('span', 'caption', '差值 ' + comparisonValue(reportValue(item, 'last10sDriftM', 'delta'), 'last10sDriftM', true)));
        option.addEventListener('click', () => { if (selected?.id !== item.id) void loadReplay(item); });
        part.append(option);
      }
      sections.push(part);
    }
    cases.replaceChildren(...sections);
    if (focusId) [...cases.querySelectorAll('button')].find(option => option.dataset.caseId === focusId)?.focus({ preventScroll: true });
  }
  async function loadReplay(item) {
    if (!active) return;
    controller?.abort();
    const request = new AbortController(); controller = request;
    const { signal } = request;
    stopReplay(); selected = item; renderCases();
    root.setAttribute('aria-busy', 'true');
    caseTitle.textContent = item.label;
    const pitch = Number.isFinite(item.initialPitchRad) ? (item.initialPitchRad * 180 / Math.PI).toFixed(2) + '°' : '—';
    caseNote.textContent = (partitions.find(([key]) => key === item.partition)?.[1] || '') + ' · 初始俯仰偏移 ' + pitch;
    table.replaceChildren(compareTable(item, report.definition?.metrics));
    for (const [index, lane] of lanes.entries()) {
      const model = index ? report.candidate : report.baseline;
      lane.name.textContent = model?.label || lane.label; lane.meta.textContent = modelText(model, index === 1);
      lane.name.title = model?.checkpoint || '';
      lane.end.textContent = termination(index ? item.candidate : item.baseline);
      lane.figureNote.hidden = false; lane.figureNote.textContent = '正在读取回放…';
    }
    retryReplay.hidden = true;
    replayStatus.textContent = '正在读取同步轨迹…';
    try {
      const query = new URLSearchParams({ caseId: item.id });
      const data = await read(API + '-replay?' + query, { signal });
      signal.throwIfAborted();
      replay = decodeComparisonReplay(data, item.id);
      seek.max = String(replay.duration); play.disabled = restart.disabled = seek.disabled = replay.duration <= 0;
      chartRegion.hidden = false;
      drawChart();
      if (typeof ResizeObserver === 'function') { plotObserver = new ResizeObserver(drawChart); plotObserver.observe(chart); }
      showFrame(0);
      replayStatus.textContent = '';
    } catch (error) {
      if (signal.aborted) return;
      replayStatus.textContent = '轨迹读取失败：' + error.message;
      for (const lane of lanes) lane.figureNote.textContent = '暂时无法读取回放';
      retryReplay.hidden = false;
      root.setAttribute('aria-busy', 'false');
      return;
    }
    try {
      if (!scene) {
        const data = await read(API + '-scene', { signal });
        signal.throwIfAborted();
        scene = data;
      }
      const { createPoseRenderer } = await import('./pose-renderer.mjs');
      signal.throwIfAborted();
      for (const lane of lanes) {
        const canvas = h('canvas');
        canvas.setAttribute('role', 'img'); canvas.setAttribute('aria-label', lane.label + '机器人回放');
        lane.preview.prepend(canvas); lane.canvas = canvas;
        const fallback = () => { if (!signal.aborted) showFallback(lane); };
        try {
          lane.renderer = createPoseRenderer(canvas, { cameraTarget: replay.cameraTarget, onError: fallback });
          lane.renderer.setScene(scene);
          lane.figureNote.hidden = true;
        } catch { fallback(); }
      }
      showFrame(currentTime, true);
    } catch {
      if (signal.aborted) return;
      for (const lane of lanes) lane.figureNote.textContent = '3D 不可用，可查看轨迹和数值。';
    } finally { if (!signal.aborted) root.setAttribute('aria-busy', 'false'); }
  }
  async function loadReport() {
    controller?.abort();
    const request = new AbortController(); controller = request;
    const { signal } = request;
    status.textContent = '正在读取已保存的对照…'; retry.hidden = true;
    try {
      const data = await read(API, { signal });
      signal.throwIfAborted();
      if (data?.schemaVersion !== 1 || !Array.isArray(data.cases) || !data.cases.length) throw new Error('没有可读取的模型对照。');
      report = data;
      title.textContent = data.title || '已有模型比较';
      purpose.textContent = '两份固定策略在相同初态下的实测仿真回放。候选是事后选出的中间检查点，差异不能单独归因于轮角奖励权重。';
      archive.href = API + '-archive'; archive.hidden = false;
      method.textContent = '差值为候选减基线。' + (data.worstCaseRule || '最差初态优先考虑提前终止，再按候选末段位移排序。');
      definitionList.replaceChildren(...metrics.flatMap(([key, label]) => typeof data.definition?.metrics?.[key] === 'string'
        ? [h('dt', '', label), h('dd', 'caption', data.definition.metrics[key])] : []));
      metricDefinitions.hidden = !definitionList.childElementCount;
      status.textContent = '';
      layout.hidden = false;
      await loadReplay(data.cases.find(item => item.id === data.worstCaseId) || data.cases[0]);
    } catch (error) {
      if (signal.aborted) return;
      status.textContent = '比较读取失败：' + error.message; retry.hidden = false;
    }
  }
  play.addEventListener('click', () => { if (playing) pause(); else start(); });
  restart.addEventListener('click', () => { pause(); showFrame(0); start(); });
  seek.addEventListener('input', () => { pause(); showFrame(Number(seek.value)); });
  retry.addEventListener('click', loadReport);
  retryReplay.addEventListener('click', () => loadReplay(selected));
  const onVisibility = () => { if (document.hidden) pause(); };
  document.addEventListener('visibilitychange', onVisibility);
  stopReplay();
  return {
    activate() {
      if (active) return;
      active = true;
      if (selected) void loadReplay(selected);
      else void loadReport();
    },
    deactivate() {
      if (!active) return;
      active = false; controller?.abort(); controller = null; scene = null;
      stopReplay(); root.setAttribute('aria-busy', 'false');
    },
    destroy() { this.deactivate(); document.removeEventListener('visibilitychange', onVisibility); },
  };
}
