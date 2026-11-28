import { createNetworkFigure } from './legwheel-network.mjs';

const STORAGE_KEY = 'tenny-legwheel-policy-draft-v1';
const MAX_HIDDEN = 7;
const WIDTH_LIMIT = 512;
const ACTIVATIONS = ['silu', 'linear'];
const INPUT = 'input', OUTPUT = 'output';
const idPattern = /^[a-z][a-z0-9-]{0,39}$/;
const widthValid = size => Number.isInteger(size) && size >= 1 && size <= WIDTH_LIMIT;

export function clonePolicyDraft(module) {
  const actor = module?.actor;
  const layers = actor?.layers;
  if (!Array.isArray(layers) || layers.length < 2 || layers.length > MAX_HIDDEN + 2
      || layers[0].size !== 26 || layers.at(-1).size !== 8 || layers.at(-1).activation !== 'linear'
      || layers.slice(1).some(layer => layer.kind !== 'dense' || !widthValid(layer.size) || !ACTIVATIONS.includes(layer.activation))) return null;
  const keys = layers.map((_, index) => index === 0 ? INPUT : index === layers.length - 1 ? OUTPUT : 'layer-' + index);
  const edges = Array.isArray(actor.edges) ? actor.edges : [];
  if (edges.some(edge => edge.kind !== 'dense' && !(edge.kind === 'skip' && edge.mapping === 'identity' && edge.merge === 'preactivation-add'))) return null;
  return {
    base: module.label || module.id, id: '', label: '', nextLayer: layers.length - 1,
    hidden: layers.slice(1, -1).map((layer, index) => ({ key: keys[index + 1], size: layer.size, activation: layer.activation })),
    skips: edges.filter(edge => edge.kind === 'skip').map(edge => ({ from: keys[edge.from], to: keys[edge.to] })),
  };
}

function draftNodes(draft) {
  return [{ key: INPUT, label: 'Actor 输入', size: 26 }, ...draft.hidden.map((layer, index) => ({
    ...layer, label: '隐藏层 ' + (index + 1),
  })), { key: OUTPUT, label: '策略头', size: 8, activation: 'linear' }];
}

export function describePolicyDraft(draft) {
  const nodes = draftNodes(draft);
  const indices = new Map(nodes.map((node, index) => [node.key, index]));
  const errors = [], skips = [], seen = new Set();
  if (draft.hidden.length > MAX_HIDDEN) errors.push('最多可添加 7 个隐藏层。');
  for (const node of nodes.slice(1)) {
    if (!widthValid(node.size) || !ACTIVATIONS.includes(node.activation)) errors.push(node.label + '须使用 1 至 512 的整数宽度和有效激活。');
  }
  for (const edge of draft.skips) {
    const from = indices.get(edge.from), to = indices.get(edge.to);
    const key = from + '-' + to;
    if (!Number.isInteger(from) || !Number.isInteger(to) || from >= to || nodes[from].size !== nodes[to].size || !widthValid(nodes[from].size) || seen.has(key)) {
      errors.push('跳连须在不同、等宽的层之间向后连接。请调整或移除标出的连线。');
      continue;
    }
    seen.add(key);
    skips.push({ from, to });
  }
  skips.sort((left, right) => left.to - right.to || left.from - right.from);
  return { nodes, skips, errors: [...new Set(errors)] };
}

export function draftDeclaration(draft) {
  const { nodes, skips, errors: structureErrors } = describePolicyDraft(draft);
  const id = draft.id.trim(), label = draft.label.trim();
  const idError = !idPattern.test(id) || id === 'original' ? '模块 ID 须含 1 至 40 个小写字母、数字或连字符，首字符须为字母。' : '';
  const nameError = !label || [...label].length > 80 || /[\p{Cc}\p{Cf}]/u.test(label) ? '模块名称须含 1 至 80 个可见字符。' : '';
  const errors = [...structureErrors, idError, nameError].filter(Boolean);
  return {
    errors, visibleErrors: [...structureErrors, id && idError, label && nameError].filter(Boolean),
    declaration: errors.length ? null : { schemaVersion: 1, id, label, inputSize: nodes[0].size,
      layers: nodes.slice(1).map(({ size, activation }) => ({ size, activation })), skips },
  };
}

export function draftActorNetwork(draft) {
  const { nodes, skips } = describePolicyDraft(draft);
  if (nodes.some(node => !widthValid(node.size))) return null;
  const layers = nodes.map((node, index) => ({ index, kind: index ? 'dense' : 'input', size: node.size, activation: node.activation ?? null }));
  const edges = layers.slice(1).map((layer, index) => ({
    from: index, to: index + 1, kind: 'dense', parameters: (layers[index].size + 1) * layer.size,
  }));
  edges.push(...skips.map(edge => ({ ...edge, kind: 'skip', parameters: 0, mapping: 'identity', merge: 'preactivation-add' })));
  return { schemaVersion: 1, actor: { source: 'draft', layers, edges, normalization: { kind: 'running-standardization' },
    trainingDistribution: { kind: 'tanh-normal' }, outputGroups: [
      { id: 'location', label: '动作分布位置参数', start: 0, count: 4, activation: 'tanh', usedByDeployment: true },
      { id: 'scale', label: '训练分布尺度参数', start: 4, count: 4, activation: 'softplus', usedByDeployment: false },
    ] } };
}

export function removeDraftLayer(draft, key) {
  if (draft.skips.some(edge => edge.from === key || edge.to === key)) return false;
  draft.hidden = draft.hidden.filter(layer => layer.key !== key);
  return true;
}

function h(tag, className = '', text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
function button(text, listener, className = 'secondary') {
  const node = h('button', className, text); node.type = 'button'; node.addEventListener('click', listener); return node;
}
function label(text, input) {
  const node = h('label', '', text); node.append(input); return node;
}
function option(text, value) {
  const item = h('option', '', text); item.value = value; return item;
}
function readDraft() {
  try {
    const value = JSON.parse(localStorage.getItem(STORAGE_KEY));
    if (!Array.isArray(value?.hidden) || value.hidden.length > MAX_HIDDEN || !Array.isArray(value.skips)
        || !Number.isSafeInteger(value.nextLayer) || value.nextLayer < 1
        || typeof value.id !== 'string' || typeof value.label !== 'string' || typeof value.base !== 'string') return null;
    const keys = new Set();
    for (const layer of value.hidden) {
      if (!/^layer-[1-9][0-9]*$/.test(layer?.key) || keys.has(layer.key)
          || Number(layer.key.slice(6)) >= value.nextLayer || !ACTIVATIONS.includes(layer.activation)) return null;
      keys.add(layer.key);
    }
    return value.skips.every(edge => typeof edge?.from === 'string' && typeof edge?.to === 'string') ? value : null;
  } catch { return null; }
}
function storeDraft(value) {
  try {
    if (value) localStorage.setItem(STORAGE_KEY, JSON.stringify(value));
    else localStorage.removeItem(STORAGE_KEY);
  } catch { /* Optional draft persistence. */ }
}

export function createPolicyEditor({ root, openButton, onSave }) {
  let draft = readDraft(), module = null, modelInterface = null, allowed = false, busy = false, canTrain = false;
  let graphKey = '', notice = '', anchorOpened = false;
  const heading = h('div', 'editor-heading'), name = h('h2', '', '策略结构草稿'), source = h('p', 'hint');
  const close = button('收起编辑器', () => { root.hidden = true; updateOpenButton(); openButton.focus(); });
  const headingActions = h('div', 'editor-heading-actions');
  const jump = button('查看草稿图', () => { graph.scrollIntoView({ block: 'start' }); graph.focus({ preventScroll: true }); }, 'secondary editor-preview-jump');
  headingActions.append(jump, close); heading.append(name, headingActions);
  const labels = h('div', 'editor-labels'), displayName = h('input'), moduleId = h('input');
  displayName.id = 'legwheel-editor-name'; displayName.maxLength = 80;
  moduleId.id = 'legwheel-editor-id'; moduleId.maxLength = 40; moduleId.autocapitalize = 'none'; moduleId.spellcheck = false;
  labels.append(label('新模块名称', displayName), label('新模块 ID', moduleId));
  const layerList = h('div', 'editor-layers');
  const layerHeader = h('div', 'editor-layer editor-layer-header');
  layerHeader.setAttribute('aria-hidden', 'true');
  for (const text of ['隐藏层', '宽度', '激活']) layerHeader.append(h('span', '', text));
  const addLayer = button('添加隐藏层', () => {
    if (draft.hidden.length >= MAX_HIDDEN) return;
    const size = [...draft.hidden].reverse().find(layer => widthValid(layer.size))?.size || 32;
    draft.hidden.push({ key: 'layer-' + draft.nextLayer++, size, activation: 'silu' });
    changed(true);
    layerList.lastElementChild?.querySelector('input')?.focus();
  });
  addLayer.id = 'legwheel-add-layer';
  const skipList = h('ul', 'editor-skips'), skipFrom = h('select'), skipTo = h('select');
  skipFrom.id = 'legwheel-skip-from'; skipTo.id = 'legwheel-skip-to';
  const addSkip = button('添加跳连', () => {
    const from = skipFrom.value, to = skipTo.value;
    if (!from || !to) return;
    draft.skips.push({ from, to }); changed();
  });
  addSkip.id = 'legwheel-add-skip';
  const skipControls = h('div', 'editor-skip-controls');
  skipControls.append(label('跳连源层', skipFrom), label('跳连目标层', skipTo), addSkip);
  const feedback = h('p', 'hint editor-feedback'); feedback.id = 'legwheel-editor-feedback'; feedback.setAttribute('role', 'status');
  const graph = h('div', 'editor-graph'); graph.id = 'legwheel-editor-graph';
  graph.tabIndex = -1;
  const graphContents = h('div');
  const zoom = button('原尺寸', () => {
    const enlarged = graph.classList.toggle('editor-enlarged');
    zoom.textContent = enlarged ? '适应宽度' : '原尺寸';
    zoom.setAttribute('aria-pressed', String(enlarged));
  }, 'secondary editor-zoom');
  zoom.setAttribute('aria-pressed', 'false');
  graph.append(zoom, graphContents);
  const actions = h('div', 'editor-actions');
  const save = button('保存为新模块', () => saveDraft(false));
  const saveTrain = button('保存并短训', () => saveDraft(true), '');
  save.id = 'legwheel-save-policy'; saveTrain.id = 'legwheel-save-train-policy';
  const discard = button('放弃草稿', () => {
    draft = null; storeDraft(null); root.hidden = true; graphContents.replaceChildren(); graphKey = ''; notice = '';
    updateOpenButton(); openButton.focus();
  });
  actions.append(save, saveTrain, discard);
  const layout = h('div', 'editor-layout'), controls = h('div', 'editor-controls');
  controls.append(source, labels, layerHeader, layerList, addLayer,
    h('h3', '', '同索引跳连'), skipList, skipControls,
    h('p', 'hint', '保留 26 维输入和 8 个线性策略头。短训使用内置资产，并先运行原版作者核验。'),
    actions, feedback);
  layout.append(controls, graph); root.append(heading, layout);

  function updateOpenButton() {
    openButton.hidden = !root.hidden || !draft && !clonePolicyDraft(module);
    openButton.disabled = busy;
    openButton.setAttribute('aria-expanded', String(!root.hidden));
    openButton.textContent = draft ? '继续编辑策略草稿' : '复制并编辑策略';
  }
  function changed(rebuild = false) {
    notice = ''; storeDraft(draft);
    if (rebuild) renderLayers();
    render();
  }
  function renderLayers() {
    const rows = draft.hidden.map((layer, index) => {
      const row = h('div', 'editor-layer');
      row.dataset.layerId = layer.key;
      const width = h('input'), activation = h('select');
      width.type = 'number'; width.min = '1'; width.max = String(WIDTH_LIMIT); width.step = '1'; width.value = layer.size ?? '';
      width.setAttribute('aria-label', '隐藏层 ' + (index + 1) + ' 宽度');
      activation.append(option('SiLU', 'silu'), option('线性', 'linear')); activation.value = layer.activation;
      activation.setAttribute('aria-label', '隐藏层 ' + (index + 1) + ' 激活');
      width.addEventListener('input', () => { layer.size = Number.isFinite(width.valueAsNumber) ? width.valueAsNumber : null; changed(); });
      activation.addEventListener('change', () => { layer.activation = activation.value; changed(); });
      const remove = button('删除层', () => {
        if (!removeDraftLayer(draft, layer.key)) { notice = '请先删除与这一层相连的跳连。'; render(); return; }
        changed(true); addLayer.focus();
      });
      remove.setAttribute('aria-label', '删除隐藏层 ' + (index + 1));
      row.append(h('span', '', '层 ' + (index + 1)), width, activation, remove);
      return row;
    });
    layerList.replaceChildren(...rows);
  }
  function availableTargets(nodes, sourceKey) {
    const from = nodes.findIndex(node => node.key === sourceKey);
    return from < 0 ? [] : nodes.slice(from + 1).filter(node => widthValid(node.size) && node.size === nodes[from].size
      && !draft.skips.some(edge => edge.from === sourceKey && edge.to === node.key));
  }
  function renderSkipTargets(nodes, sourceKey, oldTarget) {
    const eligible = availableTargets(nodes, sourceKey);
    skipTo.replaceChildren(...(eligible.length ? eligible.map(node => option(node.label + ' · ' + node.size, node.key)) : [option('暂无等宽目标', '')]));
    if (eligible.some(node => node.key === oldTarget)) skipTo.value = oldTarget;
    addSkip.disabled = busy || !eligible.length;
    skipTo.disabled = addSkip.disabled;
  }
  function renderSkips(nodes) {
    const byKey = new Map(nodes.map(node => [node.key, node]));
    const rows = draft.skips.map((edge, index) => {
      const a = byKey.get(edge.from), b = byKey.get(edge.to), item = h('li');
      const valid = a && b && a.size === b.size && widthValid(a.size);
      item.append(h('span', valid ? '' : 'editor-invalid', (a?.label || '已移除层') + ' → ' + (b?.label || '已移除层') + (valid ? '' : ' · 宽度不匹配')),
        button('删除跳连', () => { draft.skips.splice(index, 1); changed(); skipFrom.focus(); }));
      return item;
    });
    skipList.replaceChildren(...rows); skipList.hidden = !rows.length;
    const currentFrom = skipFrom.value, currentTo = skipTo.value;
    const sources = nodes.filter(node => availableTargets(nodes, node.key).length);
    skipFrom.replaceChildren(...(sources.length ? sources.map(node => option(node.label + ' · ' + node.size, node.key)) : [option('暂无可用源层', '')]));
    if (sources.some(node => node.key === currentFrom)) skipFrom.value = currentFrom;
    skipFrom.disabled = busy || !sources.length;
    renderSkipTargets(nodes, skipFrom.value, currentTo);
  }
  function render() {
    updateOpenButton();
    if (root.hidden || !draft) return;
    source.textContent = '来源 · ' + draft.base;
    const { nodes } = describePolicyDraft(draft);
    renderSkips(nodes);
    const { errors, visibleErrors } = draftDeclaration(draft);
    feedback.textContent = notice || visibleErrors.join(' ');
    for (const control of [displayName, moduleId, discard, ...layerList.querySelectorAll('input, select, button'), ...skipList.querySelectorAll('button')]) control.disabled = busy;
    close.disabled = busy;
    addLayer.disabled = busy || draft.hidden.length >= MAX_HIDDEN;
    save.disabled = busy || !allowed || Boolean(errors.length);
    saveTrain.disabled = save.disabled || !canTrain;
    const network = draftActorNetwork(draft);
    const key = JSON.stringify([network, modelInterface?.observation?.actor?.fields, modelInterface?.action?.fields]);
    if (key !== graphKey) {
      graphKey = key;
      graphContents.replaceChildren(network && modelInterface ? createNetworkFigure(network, modelInterface) : h('p', 'hint', '宽度有效且接口已读取后显示草稿图。'));
    }
  }
  async function saveDraft(train) {
    if (busy || !allowed || (train && !canTrain)) return;
    const { declaration } = draftDeclaration(draft);
    if (!declaration) return;
    busy = true; notice = train ? '正在保存新模块并准备试验…' : '正在保存新模块…'; render();
    try {
      await onSave(declaration, { train });
      draft = null; storeDraft(null); root.hidden = true; graphContents.replaceChildren(); graphKey = ''; notice = '';
    } catch (error) { notice = error.message || '保存未确认。草稿仍可编辑。'; }
    finally { busy = false; render(); }
  }
  displayName.addEventListener('input', () => { draft.label = displayName.value; changed(); });
  moduleId.addEventListener('input', () => { draft.id = moduleId.value; changed(); });
  skipFrom.addEventListener('change', () => renderSkipTargets(draftNodes(draft), skipFrom.value, ''));
  function open() {
    if (!draft) draft = clonePolicyDraft(module);
    if (!draft) return false;
    storeDraft(draft); root.hidden = false; displayName.value = draft.label; moduleId.value = draft.id;
    renderLayers(); render(); displayName.focus();
    return true;
  }
  openButton.addEventListener('click', open);
  return {
    update(state) {
      ({ module, modelInterface, allowed, canTrain } = state);
      if (state.autoOpen && !anchorOpened && root.hidden) anchorOpened = open();
      render();
    },
  };
}
