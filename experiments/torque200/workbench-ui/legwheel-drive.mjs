const ENDPOINT = '/api/workbench/v1/legwheel-drive';
const MOVEMENT_KEYS = new Set(['KeyW', 'KeyA', 'KeyS', 'KeyD']);
const defaultCommand = Object.freeze({ forward: 0, yaw: 0, height: -0.25, roll: 0 });
const neutral = () => ({ ...defaultCommand });
const clamp = (value, [low, high]) => Math.max(low, Math.min(high, value));
const sameCommand = (left, right) => Object.keys(defaultCommand).every(key => left[key] === right?.[key]);
const freshRequestId = () => Array.from(crypto.getRandomValues(new Uint8Array(16)), byte => byte.toString(16).padStart(2, '0')).join('');
const statuses = {
  loading: '正在加载权重与仿真', preparing: '正在准备', ready: '已就绪，等待起步', running: '试驾中',
  paused: '已暂停', ended: '已终止', error: '试驾失败', closing: '正在释放', closed: '已关闭',
};
const terminationLabels = { pitch_limit: '俯仰超限', roll_limit: '横滚超限', environment_done: '环境终止', time_limit: '达到时限' };

export function driveAxesForKeys(keys) {
  return {
    forward: Number(keys.has('KeyW')) - Number(keys.has('KeyS')),
    yaw: Number(keys.has('KeyA')) - Number(keys.has('KeyD')),
  };
}
export function driveAxesForPointer(x, y, bounds) {
  if (bounds.width <= 0 || bounds.height <= 0) return { forward: 0, yaw: 0 };
  const horizontal = 2 * (x - bounds.left) / bounds.width - 1;
  const vertical = 2 * (y - bounds.top) / bounds.height - 1;
  const length = Math.hypot(horizontal, vertical);
  if (length <= .1) return { forward: 0, yaw: 0 };
  const scale = Math.min(1, (length - .1) / .9) / length;
  return { forward: -vertical * scale, yaw: -horizontal * scale };
}
export function scaleDriveAxes(axes, limits) {
  const scale = (value, [low, high]) => {
    const bound = value >= 0 ? high : -low;
    return clamp(Number((clamp(value, [-1, 1]) * bound).toFixed(3)), [low, high]) || 0;
  };
  return { forward: scale(axes.forward, limits.forward), yaw: scale(axes.yaw, limits.yaw) };
}
function checkedLimits(value) {
  if (!value) return null;
  const limits = {};
  for (const [key, midpoint] of Object.entries(defaultCommand)) {
    const { min, max, neutral } = value[key] || {};
    if (!Number.isFinite(min) || !Number.isFinite(max) || neutral !== midpoint || min > midpoint || max < midpoint) return null;
    limits[key] = [min, max];
  }
  return limits;
}

function h(tag, className = '', text) {
  const node = document.createElement(tag); if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
function button(text, id, className = 'secondary') {
  const node = h('button', className, text); node.type = 'button'; node.id = id; return node;
}
function detail(label, value) {
  const node = h('div'); node.append(h('dt', '', label), value); return node;
}
function shortNumber(value, decimals = 3) {
  return Number.isFinite(value) ? Number(value.toFixed(decimals)).toLocaleString('zh-CN') : '—';
}
async function rpc({ body, sessionId, scene = false, signal, keepalive } = {}) {
  const query = sessionId ? '?' + new URLSearchParams({ sessionId, ...(scene ? { view: 'scene' } : {}) }) : '';
  const response = await fetch(ENDPOINT + query, {
    method: body ? 'POST' : 'GET', signal, keepalive, cache: 'no-store',
    headers: body ? { 'Content-Type': 'application/json' } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  const value = await response.json().catch(() => null);
  if (!response.ok || !value) throw Object.assign(new Error(value?.error?.message || '请求未确认（HTTP ' + response.status + '）。'), { status: response.status });
  return value;
}

export function createLegwheelDrive({ root }) {
  let experiment = null, available = false, scope = null;
  const keys = new Set();
  let pointer = null, pointerAxes = { forward: 0, yaw: 0 };
  const head = h('div', 'drive-header'), intro = h('div', 'drive-intro');
  intro.append(h('h3', '', '手动试驾'), h('p', 'hint', '按 W/A/S/D 或拖动屏幕摇杆，操控这次保存的模型。'));
  const open = button('打开试驾', 'legwheel-drive-open', 'main-action');
  const checkpoint = h('p', 'hint drive-checkpoint'); checkpoint.id = 'legwheel-drive-checkpoint';
  const availability = h('p', 'hint drive-availability'); availability.hidden = true;
  head.append(intro, open);
  const panel = h('div', 'drive-panel'); panel.id = 'legwheel-drive-panel'; panel.hidden = true;
  open.setAttribute('aria-expanded', 'false'); open.setAttribute('aria-controls', panel.id);
  const phaseText = h('p', 'drive-status'); phaseText.id = 'legwheel-drive-status'; phaseText.setAttribute('role', 'status');
  const failure = h('p', 'hint drive-failure'); failure.id = 'legwheel-drive-feedback';
  const body = h('div', 'drive-body'), screen = h('div', 'drive-screen');
  screen.id = 'legwheel-drive-screen';
  const pictureNote = h('p', 'hint', '等待真实仿真画面。'); screen.append(pictureNote);
  const telemetry = h('dl', 'stats drive-telemetry'), time = h('dd'), steps = h('dd'), termination = h('dd');
  time.id = 'legwheel-drive-time'; steps.id = 'legwheel-drive-steps'; termination.id = 'legwheel-drive-termination';
  telemetry.append(detail('仿真时间', time), detail('控制步', steps), detail('终止原因', termination));
  const picture = h('div', 'drive-picture'); picture.append(screen, telemetry);
  const controls = h('div', 'drive-controls'), hold = h('div', 'drive-stick');
  hold.id = 'legwheel-drive-stick'; hold.tabIndex = 0; hold.setAttribute('role', 'group');
  hold.setAttribute('aria-label', '方向摇杆，W/S 控制前后，A/D 控制偏航，空格开始或暂停');
  const thumb = h('span', 'drive-thumb'); hold.append(thumb);
  const inputs = h('div', 'drive-sliders'), sliders = {};
  for (const [key, label, unit] of [['height', '高度指令（大腿角）', 'rad'], ['roll', '横滚指令', 'rad']]) {
    const field = h('label', 'drive-slider', label), range = h('input'), output = h('output');
    range.id = 'legwheel-drive-' + key; range.type = 'range'; range.step = '.005'; range.value = String(defaultCommand[key]);
    output.textContent = defaultCommand[key] + ' ' + unit;
    field.append(range, output); inputs.append(field); sliders[key] = { range, output, unit };
  }
  const commandText = h('p', 'hint drive-command'); commandText.id = 'legwheel-drive-command';
  const explanation = h('p', 'hint', '就绪后推摇杆或按 W/S、A/D，可带指令起步。松开方向归中。');
  const actions = h('div', 'stage-actions');
  const run = button('静止起步', 'legwheel-drive-run', '');
  const reset = button('复位', 'legwheel-drive-reset');
  const stop = button('停止并关闭', 'legwheel-drive-stop');
  const retry = button('重新打开', 'legwheel-drive-retry');
  actions.append(run, reset, stop, retry);
  controls.append(hold, explanation, commandText, inputs, actions);
  body.append(picture, controls); panel.append(phaseText, failure, body, checkpoint); root.append(head, availability, panel);

  function matches(current) { return scope === current; }
  function stateName(current) { return current?.state?.status || current?.phase || 'closed'; }
  function canControl(current) {
    return Boolean(current?.id && current.limits && ['ready', 'paused', 'running'].includes(stateName(current)));
  }
  function render() {
    const current = scope, phase = stateName(current), stopped = ['error', 'closed'].includes(phase);
    const report = experiment?.stages?.train?.report;
    root.hidden = !report?.evaluation;
    open.disabled = !current && !available;
    open.textContent = current ? '关闭试驾' : '打开试驾';
    open.setAttribute('aria-expanded', String(Boolean(current)));
    panel.hidden = !current;
    root.dataset.phase = phase;
    const path = report?.evaluation?.checkpoint || report?.training?.checkpoint;
    const hash = report?.evaluation?.checkpointSha256 || report?.training?.checkpointSha256 || '';
    checkpoint.textContent = path ? '已保存检查点 ' + path + (hash ? ' · ' + hash.slice(0, 12) : '') : '检查点未报告';
    checkpoint.title = hash;
    availability.hidden = Boolean(current || available || !report?.evaluation);
    availability.textContent = availability.hidden ? '' : experiment.canDrive === true ? '恢复连接后可试驾。' : '这条记录暂未提供试驾。';
    if (!current) return;
    const label = statuses[phase] || '正在读取状态';
    if (phaseText.textContent !== label) phaseText.textContent = label;
    failure.textContent = current.error || current.pictureError || '';
    time.textContent = Number.isFinite(current.state?.simulatedSeconds) ? shortNumber(current.state.simulatedSeconds) + ' 秒' : '—';
    steps.textContent = shortNumber(current.state?.controlSteps, 0);
    const reason = current.state?.terminationReason;
    termination.textContent = reason ? String(reason).split('+').map(value => terminationLabels[value] || value).join('、') : '—';
    const controlsEnabled = canControl(current) && !current.operation && !current.awaiting;
    hold.setAttribute('aria-disabled', String(!controlsEnabled));
    hold.dataset.active = String(controlsEnabled);
    const { axes, command } = current;
    hold.style.setProperty('--drive-x', String(-axes.yaw));
    hold.style.setProperty('--drive-y', String(-axes.forward));
    const applied = current.state?.appliedCommand;
    commandText.textContent = applied && ['running', 'ended'].includes(phase)
      ? '指令 ' + shortNumber(command.forward) + ' m/s · ' + shortNumber(command.yaw) + ' rad/s'
        + ' · 已应用 ' + shortNumber(applied.forward) + ' m/s / ' + shortNumber(applied.yaw) + ' rad/s'
      : '指令 ' + shortNumber(command.forward) + ' m/s · ' + shortNumber(command.yaw) + ' rad/s';
    for (const [key, { range, output, unit }] of Object.entries(sliders)) {
      if (current.limits) { range.min = String(current.limits[key][0]); range.max = String(current.limits[key][1]); }
      range.disabled = !controlsEnabled;
      if (Number(range.value) !== command[key]) range.value = String(command[key]);
      output.textContent = shortNumber(command[key]) + ' ' + unit;
    }
    run.disabled = !controlsEnabled;
    run.textContent = phase === 'running' ? '暂停' : phase === 'paused' ? '继续' : '开始';
    reset.disabled = !current.id || Boolean(current.operation || current.awaiting) || !['ready', 'running', 'paused', 'ended'].includes(phase);
    retry.hidden = !stopped;
    retry.disabled = !available;
  }

  function release(sessionId, requestId) {
    if (sessionId || requestId) void rpc({ body: { action: 'close', ...(sessionId ? { sessionId } : { requestId }) }, keepalive: true }).catch(() => {});
  }
  function dispose(current) {
    clearTimeout(current.pollTimer); clearTimeout(current.commandTimer);
    current.abort.abort();
    current.renderer?.dispose(); current.canvas?.remove();
    release(current.id, current.requestId);
  }
  function forgetInput() {
    keys.clear();
    const captured = pointer;
    pointer = null; pointerAxes = { forward: 0, yaw: 0 };
    if (captured !== null && hold.hasPointerCapture(captured)) hold.releasePointerCapture(captured);
  }
  function close() {
    if (!scope) return;
    const current = scope; scope = null;
    forgetInput();
    dispose(current); render();
  }
  function unusable(current, error) {
    if (!matches(current)) return;
    dispose(current);
    current.id = null; current.state = null; current.phase = 'closed'; current.operation = null;
    current.error = error.message || '试驾连接已中断。';
    pictureNote.hidden = false; pictureNote.textContent = '试驾已停止。';
    forgetInput(); render();
  }
  function pollSoon(current, immediate = false) {
    clearTimeout(current.pollTimer);
    if (!matches(current) || !current.id || current.operation || current.polling || document.hidden) return;
    const phase = stateName(current);
    if (phase === 'error' || phase === 'closed') return;
    current.pollTimer = setTimeout(() => poll(current), immediate ? 0 : phase === 'running' || current.awaiting ? 75 : 400);
  }
  async function poll(current) {
    if (!matches(current) || !current.id || current.operation) return;
    current.polling = true;
    const revision = current.revision;
    try {
      const value = await rpc({ sessionId: current.id, signal: current.abort.signal });
      if (matches(current) && revision === current.revision) update(current, value);
    } catch (error) {
      if (matches(current) && revision === current.revision && !current.abort.signal.aborted) unusable(current, error);
    } finally { current.polling = false; pollSoon(current); }
  }
  async function prepareRenderer(current) {
    if (current.sceneRequested || !current.id) return;
    current.sceneRequested = true;
    try {
      const sceneResult = await rpc({ sessionId: current.id, scene: true, signal: current.abort.signal });
      const scene = sceneResult.scene || sceneResult;
      const [{ createPoseRenderer }, { decodePose }] = await Promise.all([import('./pose-renderer.mjs'), import('./pose-stream.mjs')]);
      if (!matches(current) || current.abort.signal.aborted) return;
      const canvas = h('canvas'); canvas.setAttribute('role', 'img'); canvas.setAttribute('aria-label', '本次检查点的实时机器人姿态');
      screen.append(canvas); current.canvas = canvas;
      current.renderer = createPoseRenderer(canvas, { onError: error => pictureFailed(current, error) });
      current.renderer.setScene(scene);
      current.decodePose = decodePose;
      current.meshes = scene.meshes.length;
      draw(current);
    } catch (error) { if (!current.abort.signal.aborted) pictureFailed(current, error); }
  }
  function pictureFailed(current, error) {
    if (!matches(current)) return;
    current.renderer?.dispose(); current.renderer = null; current.canvas?.remove(); current.canvas = null;
    current.pictureError = /WebGL/i.test(error.message || '') ? '浏览器无法绘制试驾画面。'
      : '画面不可用：' + (error.message || '无法绘制姿态。');
    pictureNote.hidden = false; pictureNote.textContent = '可继续查看控制与终止数据。'; render();
  }
  function draw(current) {
    const pose = current.state?.pose;
    if (!current.renderer || !pose || pose === current.lastPose) return;
    try {
      current.renderer.draw(current.decodePose(pose, current.meshes));
      current.lastPose = pose; pictureNote.hidden = true;
    } catch (error) { pictureFailed(current, error); }
  }
  function update(current, result) {
    if (!matches(current)) return;
    if (result.sessionId !== current.id || result.experimentId !== current.experimentId || !result.state) {
      unusable(current, new Error('试驾回执与当前试验不一致。')); return;
    }
    current.limits = checkedLimits(result.limits) || current.limits;
    current.state = result.state;
    current.error = result.state.error || '';
    if (current.awaiting) {
      const { action, until } = current.awaiting, phase = result.state.status;
      const finished = action === 'run' ? ['running', 'ended'].includes(phase)
        : action === 'pause' ? ['paused', 'ended'].includes(phase)
          : phase === 'ready' && result.state.controlSteps === 0;
      if (finished || ['error', 'closed', 'closing'].includes(phase)) current.awaiting = null;
      else if (performance.now() >= until) { current.awaiting = null; current.error = '操作已提交，暂未收到仿真状态回执。'; }
    }
    if (result.sceneReady) void prepareRenderer(current);
    if (result.state.pose) draw(current);
    render();
  }
  async function launch() {
    if (!available || !experiment) return;
    close();
    const current = {
      experimentId: experiment.id, requestId: freshRequestId(), phase: 'loading', id: null, state: null, limits: null, abort: new AbortController(), sequence: 0,
      operation: null, revision: 0, command: neutral(), lastSent: null, commandRequest: null, axes: { forward: 0, yaw: 0 },
    };
    scope = current;
    pictureNote.hidden = false; pictureNote.textContent = '正在加载本次检查点…'; render();
    try {
      const result = await rpc({ body: { action: 'open', experimentId: current.experimentId, requestId: current.requestId } });
      if (!matches(current)) { release(result.sessionId); return; }
      current.id = result.sessionId;
      update(current, result); pollSoon(current);
    } catch (error) { if (matches(current)) unusable(current, error); }
  }
  function scheduleCommand(current, immediate = false) {
    const same = sameCommand(current.command, current.lastSent);
    const renew = stateName(current) === 'running' && !sameCommand(current.command, defaultCommand);
    if (!canControl(current) || current.operation || current.commandRequest || (same && !renew)) return;
    if (current.commandTimer != null && !immediate) return;
    clearTimeout(current.commandTimer);
    current.commandTimer = setTimeout(() => {
      current.commandTimer = null;
      if (!matches(current) || current.operation || !canControl(current)) return;
      const command = { ...current.command };
      current.commandRequest = rpc({ body: { action: 'command', sessionId: current.id, command, sequence: ++current.sequence }, signal: current.abort.signal })
        .then(() => { current.lastSent = command; })
        .catch(error => { if (matches(current) && !current.abort.signal.aborted) unusable(current, error); })
        .finally(() => { current.commandRequest = null; if (matches(current)) scheduleCommand(current); });
    }, same ? 100 : immediate ? 0 : 50);
  }
  async function operate(action) {
    const current = scope;
    if (!current?.id || current.operation || current.awaiting) return;
    const command = { ...current.command };
    if (action !== 'run') clearInput(true);
    clearTimeout(current.commandTimer); current.commandTimer = null; clearTimeout(current.pollTimer);
    current.operation = action; current.revision++; render();
    try {
      await current.commandRequest;
      if (!matches(current) || !current.id) return;
      const result = await rpc({ body: { action, sessionId: current.id, sequence: ++current.sequence,
        ...(action === 'run' ? { command } : {}) }, signal: current.abort.signal });
      if (!matches(current)) return;
      current.awaiting = { action, until: performance.now() + 3000 };
      if (action === 'run' || action === 'reset') current.lastSent = action === 'run' ? command : neutral();
      update(current, result);
    } catch (error) {
      if (matches(current) && !current.abort.signal.aborted) unusable(current, error);
    } finally {
      if (matches(current)) { current.operation = null; render(); pollSoon(current, true); scheduleCommand(current, true); }
    }
  }
  function clearInput(all = false) {
    forgetInput();
    const current = scope;
    if (!current) return;
    current.axes = { forward: 0, yaw: 0 };
    current.command = { ...current.command, ...(all ? neutral() : current.axes) };
    render(); scheduleCommand(current, true);
  }
  function applyInput(start = false) {
    const current = scope;
    if (!current?.limits) return;
    current.axes = pointer === null ? driveAxesForKeys(keys) : pointerAxes;
    current.command = { ...current.command, ...scaleDriveAxes(current.axes, current.limits) };
    render();
    if (start && stateName(current) === 'ready' && (current.command.forward || current.command.yaw)) void operate('run');
    else scheduleCommand(current, !current.command.forward && !current.command.yaw);
  }
  hold.addEventListener('pointerdown', event => {
    if (pointer !== null || !canControl(scope) || event.button !== 0) return;
    hold.focus({ preventScroll: true });
    pointer = event.pointerId;
    try { hold.setPointerCapture(pointer); } catch { /* Synthetic pointers may not have capture. */ }
    pointerAxes = driveAxesForPointer(event.clientX, event.clientY, hold.getBoundingClientRect());
    applyInput(true);
  });
  hold.addEventListener('pointermove', event => {
    if (pointer !== event.pointerId) return;
    pointerAxes = driveAxesForPointer(event.clientX, event.clientY, hold.getBoundingClientRect());
    applyInput(true);
  });
  for (const name of ['pointerup', 'pointercancel', 'lostpointercapture']) hold.addEventListener(name, event => {
    if (pointer === event.pointerId) { pointer = null; applyInput(); }
  });
  document.addEventListener('keydown', event => {
    if (event.altKey || event.metaKey || event.ctrlKey || !canControl(scope)
        || (!root.contains(event.target) && document.activeElement !== document.body)) return;
    if (event.target === hold && (event.code === 'Space' || event.code === 'Enter')) {
      event.preventDefault(); if (!event.repeat) void operate(stateName(scope) === 'running' ? 'pause' : 'run'); return;
    }
    if (!MOVEMENT_KEYS.has(event.code) || event.target?.closest?.('input, select, textarea, [contenteditable="true"]')) return;
    event.preventDefault();
    if (!keys.has(event.code)) { keys.add(event.code); applyInput(true); }
  });
  document.addEventListener('keyup', event => {
    if (keys.delete(event.code)) { event.preventDefault(); applyInput(); }
  });
  for (const [key, { range }] of Object.entries(sliders)) range.addEventListener('input', () => {
    const current = scope;
    if (!canControl(current)) return;
    current.command[key] = clamp(Number(range.value), current.limits[key]);
    render(); scheduleCommand(current);
  });
  window.addEventListener('blur', () => clearInput(true));
  root.addEventListener('focusout', event => { if (event.relatedTarget && !root.contains(event.relatedTarget)) clearInput(true); });
  window.addEventListener('pagehide', close);
  document.addEventListener('visibilitychange', () => { if (document.hidden) close(); });
  open.addEventListener('click', () => { if (scope) close(); else void launch(); });
  retry.addEventListener('click', launch);
  run.addEventListener('click', () => operate(stateName(scope) === 'running' ? 'pause' : 'run'));
  stop.addEventListener('click', close);
  reset.addEventListener('click', () => operate('reset'));
  render();
  return {
    update(value, { connected = true } = {}) {
      if (experiment?.id !== value?.id || !connected) close();
      experiment = value;
      available = connected && value?.canDrive === true;
      render();
    },
    close,
  };
}
