const SVG = 'http://www.w3.org/2000/svg';
const activated = { silu: 'SiLU', linear: '线性', tanh: 'tanh' };
const groupShortName = { location: '位置参数', scale: '尺度参数' };
const HIDDEN_PAGE_SIZE = 22;
const PREVIEW_ROWS = 9;
const ROW_HEIGHT = 19;

export function describeActorTopology(network, modelInterface) {
  const actor = network?.actor;
  const actions = modelInterface?.action?.fields;
  if (!Array.isArray(actor?.layers) || actor.layers.length < 2 || !Array.isArray(actions)) return null;
  if (actor.layers.some(layer => !Number.isInteger(layer.size) || layer.size < 1 || layer.size > 512)) return null;
  const heads = actor.layers.at(-1).size;
  const deterministicHeads = Array.from({ length: heads }, (_, index) => index)
    .filter(index => actor.outputGroups?.some(group => group.usedByDeployment === true && index >= group.start && index < group.start + group.count));
  if (!deterministicHeads.length || deterministicHeads.length !== actions.length) return null;
  const observation = new Map((modelInterface?.observation?.actor?.fields || []).map(field => [field.index, field]));
  const actionFields = new Map(actions.map(field => [field.index, field]));
  const headIndex = actor.layers.length - 1;
  const unsupported = new Set();
  const stages = [
    { kind: 'input', label: 'Actor 输入', x: 258 },
    ...actor.layers.slice(1, headIndex).map((layer, index) => {
      const known = layer.kind === 'dense';
      if (!known) unsupported.add(layer.kind || '未知层');
      return { kind: known ? 'hidden' : 'unsupported', label: (known ? '隐藏层 ' : '未展开层 ') + (index + 1), x: 397 + index * 148 };
    }),
  ];
  const headX = stages.at(-1).x + 155;
  stages.push({ kind: 'head', label: '策略头', x: headX }, { kind: 'action', label: '确定性动作', x: headX + 175 });
  const layers = [...actor.layers, { index: actor.layers.length, size: actionFields.size }].map((layer, index) => {
    const stage = stages[index];
    return {
      ...layer, ...stage, compact: stage.kind === 'hidden' && layer.size > HIDDEN_PAGE_SIZE,
      nodes: Array.from({ length: stage.kind === 'unsupported' ? 0 : layer.size }, (_, neuron) => {
        const group = actor.outputGroups?.find(item => neuron >= item.start && neuron < item.start + item.count);
        const field = stage.kind === 'input' ? observation.get(neuron) : stage.kind === 'action' ? actionFields.get(neuron) : null;
        return {
          index: neuron,
          layer: index,
          field,
          title: field?.label || field?.name || (stage.kind === 'hidden' ? stage.label + ' · 神经元 ' + neuron : stage.label + ' ' + neuron),
          group: stage.kind === 'head' ? group : null,
        };
      }),
    };
  });
  const connections = [], skips = [];
  for (const edge of Array.isArray(actor.edges) ? actor.edges : []) {
    const from = layers[edge.from], to = layers[edge.to];
    if (!from?.nodes.length || !to?.nodes.length || edge.to >= actor.layers.length || edge.from >= edge.to) {
      unsupported.add(edge.kind || '未知连线');
    } else if (edge.kind === 'dense') {
      connections.push(edge);
    } else if (edge.kind === 'skip' && edge.mapping === 'identity' && edge.merge === 'preactivation-add' && from.size === to.size) {
      skips.push(edge);
    } else unsupported.add(edge.kind || '未知连线');
  }
  const parameterCount = !unsupported.size && connections.length && connections.every(edge => Number.isInteger(edge.parameters))
    ? connections.reduce((sum, edge) => sum + edge.parameters, 0) : null;
  const hiddenCount = layers.filter(layer => layer.kind === 'hidden').reduce((sum, layer) => sum + layer.size, 0);
  const baseHeight = Math.max(555, 88 + layers[0].size * ROW_HEIGHT);
  const height = baseHeight + (skips.length ? 16 * skips.length + 24 : 0);
  return {
    layers, connections, skips, unsupported: [...unsupported], deterministicHeads, normalization: actor.normalization, hiddenCount, parameterCount,
    width: stages.at(-1).x + 225, height, baseHeight, centerY: baseHeight / 2 + 8,
  };
}

export function adjacentConnections(topology, layerIndex, nodeIndex) {
  const { layers, connections, skips, deterministicHeads } = topology;
  const selected = layers[layerIndex]?.nodes[nodeIndex];
  if (!selected) return [];
  const pairs = connections.flatMap(edge => {
    if (edge.from === layerIndex) return layers[edge.to].nodes.map(target => [selected, target, 'dense']);
    if (edge.to === layerIndex) return layers[edge.from].nodes.map(source => [source, selected, 'dense']);
    return [];
  });
  for (const edge of skips) {
    if (edge.from === layerIndex) pairs.push([selected, layers[edge.to].nodes[nodeIndex], 'skip']);
    if (edge.to === layerIndex) pairs.push([layers[edge.from].nodes[nodeIndex], selected, 'skip']);
  }
  const heads = layers.length - 2, outputs = layers.length - 1;
  if (layerIndex === heads && deterministicHeads.includes(nodeIndex)) pairs.push([selected, layers[outputs].nodes[deterministicHeads.indexOf(nodeIndex)]]);
  if (layerIndex === outputs) pairs.push([layers[heads].nodes[deterministicHeads[nodeIndex]], selected]);
  return pairs;
}

function html(tag, className = '', text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}
function svg(tag, attrs = {}, text) {
  const node = document.createElementNS(SVG, tag);
  for (const [name, value] of Object.entries(attrs)) node.setAttribute(name, value);
  if (text !== undefined) node.textContent = text;
  return node;
}
const padded = number => String(number).padStart(2, '0');
const shownUnit = unit => unit === '1' ? '无量纲' : unit || '';
const curve = (x0, y0, x1, y1) => `M ${x0} ${y0} C ${(x0 + x1) / 2} ${y0}, ${(x0 + x1) / 2} ${y1}, ${x1} ${y1}`;

function onActivate(control, activate) {
  // Chromium can adjust a synthesized touch click to a neighboring SVG target.
  // Use the original pointer target for taps while keeping native mouse clicks.
  control.addEventListener('pointerdown', event => {
    if (event.pointerType === 'touch') event.preventDefault();
  });
  control.addEventListener('pointerup', event => {
    if (event.pointerType === 'touch') activate();
  });
  control.addEventListener('click', event => {
    if (event.pointerType !== 'touch' && !event.sourceCapabilities?.firesTouchEvents) activate();
  });
}

export function hiddenNeuronSlots(size, page = null) {
  if (size <= HIDDEN_PAGE_SIZE) return Array.from({ length: size }, (_, index) => index);
  if (page === null) return [
    ...Array.from({ length: PREVIEW_ROWS }, (_, index) => index), null,
    ...Array.from({ length: PREVIEW_ROWS }, (_, index) => size - PREVIEW_ROWS + index),
  ];
  const start = page * HIDDEN_PAGE_SIZE;
  const end = Math.min(start + HIDDEN_PAGE_SIZE, size);
  return [...(start ? [null] : []), ...Array.from({ length: end - start }, (_, index) => start + index),
    ...(end < size ? [null] : [])];
}

export function layoutNetworkColumns(topology, pages = new Map()) {
  const { centerY, deterministicHeads } = topology;
  return topology.layers.map((layer, layerIndex) => {
    const visible = new Map(), gaps = [];
    const slots = layer.kind === 'hidden'
      ? hiddenNeuronSlots(layer.size, pages.get(layerIndex))
      : layer.nodes.map(node => node.index);
    for (const [row, index] of slots.entries()) {
      let y = centerY + (row - (slots.length - 1) / 2) * ROW_HEIGHT;
      if (layer.kind === 'head' || layer.kind === 'action') {
        const deterministic = layer.kind === 'action' ? index : deterministicHeads.indexOf(index);
        y = deterministic >= 0 ? centerY - 82 + deterministic * 26
          : centerY + 64 + (index - deterministicHeads.filter(head => head < index).length) * 26;
      }
      const position = { x: layer.x, y };
      if (index === null) gaps.push(position);
      else visible.set(index, position);
    }
    return { visible, gaps };
  });
}

function criticSummary(critic) {
  if (!Array.isArray(critic?.layers) || !critic.layers.length) return null;
  const details = html('details', 'network-critic');
  details.append(html('summary', '', 'Critic · 训练时的价值网络'));
  const path = html('ol', 'network-critic-path');
  for (const [index, layer] of critic.layers.entries()) {
    const label = index === 0 ? '输入观测' : index === critic.layers.length - 1 ? '状态价值' : '隐藏层 ' + index;
    const item = html('li');
    item.append(html('strong', '', String(layer.size)), html('span', '', label)); path.append(item);
  }
  details.append(path);
  return details;
}

let nextGraphId = 0;

export function createNetworkFigure(network, modelInterface) {
  const figure = html('figure', 'legwheel-network');
  const topology = describeActorTopology(network, modelInterface);
  if (!topology) {
    figure.append(html('p', 'hint', '未报告可核验的 Actor 网络结构。'));
    return figure;
  }
  const { layers, deterministicHeads, connections, skips, unsupported, normalization, width, height, baseHeight, centerY, parameterCount } = topology;
  const defaultSelection = '选择节点查看连接';
  const toolbar = html('div', 'network-toolbar');
  const selection = html('p', 'network-selected', defaultSelection);
  selection.setAttribute('aria-live', 'polite');
  const pager = html('div', 'network-pager');
  const pageLabel = html('label', 'network-page-label');
  const pageName = html('span');
  const pageSelect = html('select');
  pageLabel.append(pageName, pageSelect);
  const closePage = html('button', 'secondary', '收起');
  closePage.type = 'button';
  pager.append(pageLabel, closePage);
  pager.hidden = true;
  toolbar.append(selection, pager);
  const scroll = html('div', 'network-graph-scroll');
  scroll.tabIndex = 0;
  scroll.setAttribute('role', 'region');
  scroll.setAttribute('aria-label', 'Actor 网络拓扑，可横向滚动');
  const graph = svg('svg', { class: 'network-graph', viewBox: `0 0 ${width} ${height}`, role: 'group', 'aria-label': 'Actor 神经网络' });
  graph.style.setProperty('--network-min-width', Math.round(width * 980 / 1100) + 'px');
  scroll.append(graph);
  const arrowId = 'network-arrow-' + ++nextGraphId;
  const defs = svg('defs');
  const arrow = svg('marker', { id: arrowId, viewBox: '0 0 8 8', markerWidth: 7, markerHeight: 7,
    refX: 7, refY: 4, orient: 'auto', markerUnits: 'userSpaceOnUse' });
  arrow.append(svg('path', { d: 'M 1 1 L 7 4 L 1 7', class: 'network-arrow' })); defs.append(arrow);
  const bundles = svg('g', { class: 'network-bundles', 'aria-hidden': 'true' });
  const activeEdges = svg('g', { class: 'network-active-edges', 'aria-hidden': 'true' });
  const labels = svg('g', { class: 'network-graph-labels', 'aria-hidden': 'true' });
  const points = svg('g');
  graph.append(defs, bundles, activeEdges, labels, points);

  const pages = new Map();
  const tabStops = new Map();
  let openLayer = null, pinned = null, hovered = null, focused = null;
  let columns, buttons, foldButtons;
  const skipPath = (a, b, rank = 0) => {
    const arch = baseHeight + 22 + rank * 16;
    return `M ${a.x} ${a.y} Q ${a.x} ${arch}, ${(a.x + b.x) / 2} ${arch} Q ${b.x} ${arch}, ${b.x} ${b.y}`;
  };

  function project(node) {
    const { visible, gaps } = columns[node.layer];
    if (visible.has(node.index)) return visible.get(node.index);
    return node.index < visible.keys().next().value ? gaps[0] : gaps.at(-1);
  }
  function pathFor(from, to) {
    const a = project(from), b = project(to);
    return curve(a.x, a.y, b.x, b.y);
  }
  function updateSelection() {
    const node = hovered || focused || pinned;
    const links = node ? adjacentConnections(topology, node.layer, node.index) : [];
    const paths = new Map();
    for (const [from, to, kind] of links) {
      const d = kind === 'skip' ? skipPath(project(from), project(to), skips.length - 1) : pathFor(from, to);
      const className = kind === 'skip' ? 'network-skip-edge' : '';
      paths.set(className + d, { d, class: className });
    }
    activeEdges.replaceChildren(...[...paths.values()].map(attributes => svg('path', attributes)));
    if (!node) {
      selection.textContent = defaultSelection;
      return;
    }
    const layer = layers[node.layer];
    const label = layer.kind === 'input' ? padded(node.index) + ' · ' + node.title
      : node.group ? '头 ' + node.index + ' · ' + node.group.label : node.title;
    const skipCount = links.filter(link => link[2] === 'skip').length;
    const activation = node.group?.activation || layer.activation;
    const details = [label, shownUnit(node.field?.unit), activation && (activated[activation] || activation),
      node.field?.targetUnit && '目标单位 ' + node.field.targetUnit,
      links.length && links.length + ' 条直接连接',
      links.length > paths.size && '折叠节点合并显示',
      skipCount && skipCount + ' 条同索引相加'];
    selection.textContent = details.filter(Boolean).join(' · ');
  }

  function pin(node) {
    if (pinned) buttons[pinned.layer].get(pinned.index)?.setAttribute('aria-pressed', 'false');
    pinned = pinned === node ? null : node;
    buttons[node.layer].get(node.index).setAttribute('aria-pressed', String(pinned === node));
    updateSelection();
  }

  function setPage(layerIndex, page) {
    pages.clear();
    openLayer = layerIndex;
    pages.set(layerIndex, page);
    const layer = layers[layerIndex];
    pageName.textContent = layer.label;
    pageSelect.replaceChildren(...Array.from({ length: Math.ceil(layer.size / HIDDEN_PAGE_SIZE) }, (_, index) => {
      const first = index * HIDDEN_PAGE_SIZE;
      const last = Math.min(first + HIDDEN_PAGE_SIZE, layer.size) - 1;
      const option = html('option', '', padded(first) + '–' + padded(last));
      option.value = String(index);
      return option;
    }));
    pageSelect.value = String(page);
    pager.hidden = false;
    render();
  }

  pageSelect.addEventListener('change', () => setPage(openLayer, Number(pageSelect.value)));
  closePage.addEventListener('click', () => {
    const layer = openLayer;
    openLayer = null;
    pages.clear();
    pager.hidden = true;
    render();
    foldButtons[layer]?.focus();
  });

  function focusNode(layerIndex, nodeIndex) {
    if (!buttons[layerIndex].has(nodeIndex)) setPage(layerIndex, Math.floor(nodeIndex / HIDDEN_PAGE_SIZE));
    buttons[layerIndex].get(nodeIndex)?.focus();
  }

  function keydown(event, node) {
    const { layer, index } = node;
    const size = layers[layer].size;
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault(); pin(node); return;
    }
    let nextLayer = layer, nextIndex = index;
    switch (event.key) {
      case 'ArrowUp': nextIndex = Math.max(0, index - 1); break;
      case 'ArrowDown': nextIndex = Math.min(size - 1, index + 1); break;
      case 'Home': nextIndex = 0; break;
      case 'End': nextIndex = size - 1; break;
      case 'ArrowLeft': nextLayer = Math.max(0, layer - 1); break;
      case 'ArrowRight': nextLayer = Math.min(layers.length - 1, layer + 1); break;
      default: return;
    }
    event.preventDefault();
    if (nextLayer !== layer) {
      const direction = Math.sign(nextLayer - layer);
      while (layers[nextLayer] && !layers[nextLayer].nodes.length) nextLayer += direction;
      if (!layers[nextLayer]) return;
      nextIndex = Math.round(index * (layers[nextLayer].size - 1) / Math.max(1, size - 1));
    }
    focusNode(nextLayer, nextIndex);
  }

  function renderNode(group, node, position, tabNode, groupLabels) {
    const { layer: layerIndex, index } = node;
    const layer = layers[layerIndex], { x, y } = position;
    const groupName = node.group && (node.group.shortLabel || groupShortName[node.group.id] || node.group.label);
    const headText = node.group ? padded(index) : node.title;
    const accessible = layer.kind === 'input' ? padded(index) + ' ' + node.title : groupName ? groupName + ' ' + index : node.title;
    const unit = shownUnit(node.field?.unit);
    const control = svg('g', { class: 'network-node network-node--' + layer.kind, role: 'button',
      tabindex: index === tabNode ? '0' : '-1', 'aria-label': accessible + (unit ? '，' + unit : ''),
      'aria-pressed': String(pinned === node), 'data-layer': layerIndex, 'data-neuron': index });
    if (layer.kind === 'input') {
      control.append(svg('rect', { class: 'network-hit', x: 8, y: y - 9, width: x + 1, height: ROW_HEIGHT }),
        svg('text', { x: 14, y: y + 4, class: 'network-node-index' }, padded(index)),
        svg('text', { x: 40, y: y + 4 }, node.title));
    } else if (layer.kind === 'action' || layer.kind === 'head') {
      control.append(svg('rect', { class: 'network-hit', x: x - 8, y: y - 12, width: layer.kind === 'action' ? 205 : 57, height: 24 }),
        svg('text', { x: x + 11, y: y + 4 }, headText));
      if (groupName && !groupLabels.has(node.group.id)) {
        groupLabels.add(node.group.id);
        labels.append(svg('text', { x: x + 10, y: y - 19, class: 'network-group-label' }, groupName));
      }
    } else control.append(svg('rect', { class: 'network-hit', x: x - 12, y: y - 9, width: 24, height: ROW_HEIGHT }));
    control.append(svg('circle', { class: 'network-dot', cx: x, cy: y, r: layer.kind === 'hidden' ? 3.4 : 4 }));
    group.append(control); buttons[layerIndex].set(index, control);
    control.addEventListener('pointerenter', event => {
      if (event.pointerType === 'mouse') { hovered = node; updateSelection(); }
    });
    control.addEventListener('pointerleave', event => {
      if (event.pointerType === 'mouse') { hovered = null; updateSelection(); }
    });
    onActivate(control, () => { control.focus({ preventScroll: true }); pin(node); });
    control.addEventListener('focus', () => {
      buttons[layerIndex].get(tabStops.get(layerIndex))?.setAttribute('tabindex', '-1');
      tabStops.set(layerIndex, index);
      control.setAttribute('tabindex', '0');
      focused = node; updateSelection();
    });
    control.addEventListener('blur', () => { focused = null; updateSelection(); });
    control.addEventListener('keydown', event => keydown(event, node));
  }

  function render() {
    columns = layoutNetworkColumns(topology, pages);
    focused = hovered = null;
    if (pinned && !columns[pinned.layer].visible.has(pinned.index)) pinned = null;
    buttons = layers.map(() => new Map());
    foldButtons = [];
    bundles.replaceChildren(); labels.replaceChildren(); points.replaceChildren();
    const arrowMarker = `url(#${arrowId})`;

    for (const { from, to } of connections) {
      const a = layers[from].x + 7, b = layers[to].x - 7;
      bundles.append(svg('path', { class: 'network-trunk', d: `M ${a} ${centerY + 7} H ${b}`, 'marker-end': arrowMarker }));
    }
    const bottomPort = layerIndex => {
      const { visible, gaps } = columns[layerIndex];
      return { x: layers[layerIndex].x, y: Math.max(...[...visible.values(), ...gaps].map(p => p.y)) + 8 };
    };
    for (const [rank, edge] of skips.entries()) {
      bundles.append(svg('path', { class: 'network-skip-edge', d: skipPath(bottomPort(edge.from), bottomPort(edge.to), rank),
        'marker-end': arrowMarker, 'data-from': edge.from, 'data-to': edge.to }));
    }
    const headLayer = layers.at(-2), actionLayer = layers.at(-1);
    for (const [index, head] of deterministicHeads.entries()) {
      const a = project(headLayer.nodes[head]), b = project(actionLayer.nodes[index]);
      bundles.append(svg('path', { class: 'network-policy-edge', d: curve(a.x + 39, a.y, b.x - 7, b.y), 'marker-end': arrowMarker }));
    }

    for (const [layerIndex, layer] of layers.entries()) {
      const heading = layer.kind === 'unsupported' ? layer.label : layer.label + ' · ' + layer.size;
      labels.append(svg('text', { x: layer.x, y: 27, 'text-anchor': 'middle', class: 'network-layer-label' }, heading));
      if (!layer.nodes.length) continue;
      const group = svg('g', { role: 'group', 'aria-label': heading });
      points.append(group);
      const { visible, gaps } = columns[layerIndex];
      const indices = [...visible.keys()];
      const tabNode = visible.has(tabStops.get(layerIndex)) ? tabStops.get(layerIndex) : indices[0];
      tabStops.set(layerIndex, tabNode);
      const groupLabels = new Set();
      for (const [index, position] of visible) renderNode(group, layer.nodes[index], position, tabNode, groupLabels);
      for (const { x, y } of gaps) {
        const collapsed = svg('g', { class: 'network-node network-layer-gap', role: 'button',
          tabindex: '0', 'aria-label': '查看' + layer.label + '的神经元索引', 'data-folded-layer': layerIndex });
        collapsed.append(svg('rect', { class: 'network-hit', x: x - 15, y: y - 9, width: 30, height: ROW_HEIGHT }),
          svg('text', { x, y: y + 4, 'text-anchor': 'middle' }, '⋮'));
        const reveal = () => {
          const active = pages.get(layerIndex);
          const next = active === undefined ? Math.floor(PREVIEW_ROWS / HIDDEN_PAGE_SIZE)
            : y < centerY ? active - 1 : active + 1;
          setPage(layerIndex, Math.max(0, Math.min(Math.ceil(layer.size / HIDDEN_PAGE_SIZE) - 1, next)));
          pageSelect.focus();
        };
        onActivate(collapsed, reveal);
        collapsed.addEventListener('keydown', event => {
          if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); reveal(); }
        });
        group.append(collapsed);
        foldButtons[layerIndex] ||= collapsed;
      }
    }
    updateSelection();
  }

  render();
  figure.append(toolbar, scroll);
  const info = html('details', 'network-metadata');
  info.append(html('summary', '', '网络信息'));
  const rows = [Number.isInteger(parameterCount) && parameterCount.toLocaleString() + ' 个可训练参数',
    normalization?.kind === 'standardization' && '观测按作者训练统计量标准化。',
    normalization?.kind === 'running-standardization' && '观测按训练运行统计量标准化。',
    network.actor.trainingDistribution?.kind === 'tanh-normal' && '确定性动作由位置参数经 tanh 得到。PPO 采样也使用尺度参数。',
    skips.length && '虚线为恒等跳连。同索引源值加入目标层线性输出后再激活。'];
  for (const row of rows.filter(Boolean)) info.append(html('p', '', row));
  if (skips.length) figure.append(html('figcaption', 'network-caption', '╌ 恒等跳连'));
  if (unsupported.length) figure.append(html('p', 'hint network-caption', '这些操作暂不可展开：' + unsupported.join('、') + '。'));
  if (info.children.length > 1) figure.append(info);
  const critic = criticSummary(network.critic);
  if (critic) figure.append(critic);
  return figure;
}
