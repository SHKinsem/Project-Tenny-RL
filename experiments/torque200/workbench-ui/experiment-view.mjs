import { assetURL, displayUnit, evidenceLabel, formatExperimentValue, initialMetric, metricLabel, pairedView, rawValueTitle, stageView } from './experiment-model.mjs';

const h = (tag, className = '', text) => { const node = document.createElement(tag); if (className) node.className = className; if (text !== undefined) node.textContent = text; return node; };
const number = value => Number.isFinite(value) ? value.toLocaleString('zh-CN') : '未知';
const known = value => typeof value === 'string' && value ? value : value == null ? '未知' : typeof value === 'object' ? value.label || value.id || value.sha256 || '已记录，详见 JSON' : String(value);
const partitionLabel = partition => partition.label || ({ primary: '主初态', heldout: '预留初态' }[partition.id]) || partition.id;

export function createExperimentView({ root, read }) {
  let active = false, destroyed = false, generation = 0, listGeneration = 0, list = null, detail = null;
  let listController = null, detailController = null, selectedId = null, partition = 'primary', metric = '', listBusy = false, detailBusy = false;
  const left = h('aside', 'experiment-list'), center = h('article', 'experiment-results'), right = h('aside', 'experiment-evidence');
  left.setAttribute('aria-label', '历史实验列表'); center.setAttribute('aria-label', '实验配对结果'); right.setAttribute('aria-label', '来源与证据');
  root.append(left, center, right);
  const listHeading = h('div', 'experiment-heading'), listTitle = h('h1', '', '历史实验'), refresh = h('button', 'quiet-button', '刷新');
  refresh.type = 'button'; refresh.setAttribute('aria-label', '刷新历史实验'); listHeading.append(listTitle, refresh);
  const listState = h('p', 'caption experiment-read-state'), listProgress = h('progress', 'inline-progress'), listItems = h('div', 'experiment-list-items');
  listState.setAttribute('role', 'status'); listProgress.hidden = true; listProgress.setAttribute('aria-label', '读取历史实验'); listProgress.dataset.loading = 'true';
  left.append(listHeading, h('p', 'caption experiment-intro', '已完成的历史记录。底部仍显示当前训练状态。'), listProgress, listState, listItems);

  function state(message, busy = false) { listState.textContent = message; listProgress.hidden = !busy; refresh.disabled = busy; }
  function renderList() {
    const focusedStudyId = listItems.contains(document.activeElement) ? document.activeElement.closest('[data-study-id]')?.dataset.studyId : null;
    const items = (list?.items || []).map(item => {
      const button = h('button', 'experiment-item' + (item.id === selectedId ? ' is-selected' : ''));
      button.type = 'button'; button.setAttribute('aria-pressed', item.id === selectedId ? 'true' : 'false'); button.dataset.studyId = item.id;
      button.append(h('strong', '', item.title), h('span', 'caption', known(item.variable)), h('span', 'caption', `${number(item.seedCount)} seeds · 每次 ${number(item.stepsPerRun)} 步`));
      button.addEventListener('click', () => loadDetail(item)); return button;
    });
    listItems.replaceChildren(...items);
    if (!items.length && !listBusy) listItems.append(h('p', 'caption', '尚无登记的历史实验。'));
    if (focusedStudyId) items.find(item => item.dataset.studyId === focusedStudyId)?.focus({ preventScroll: true });
  }
  function showEmpty(message = '选择历史实验，查看配对结果和阶段证据。') {
    center.replaceChildren(h('p', 'experiment-empty', message)); right.replaceChildren();
  }
  function table(headers, rows, className = '') {
    const wrap = h('div', 'experiment-table-scroll ' + className), node = h('table', 'experiment-table'), head = h('thead'), line = h('tr');
    wrap.tabIndex = 0; wrap.setAttribute('role', 'region'); wrap.setAttribute('aria-label', headers.join('、') + '，可横向滚动');
    headers.forEach(label => { const cell = h('th', '', label); cell.scope = 'col'; line.append(cell); }); head.append(line); node.append(head);
    const body = h('tbody'); rows.forEach(cells => { const row = h('tr'); cells.forEach(value => { const cell = h('td'); cell.append(typeof value === 'string' ? document.createTextNode(value) : value); row.append(cell); }); body.append(row); });
    node.append(body); wrap.append(node); return { wrap, body };
  }
  function valueCell(value, definition, signed = false) {
    const span = h('span', 'experiment-value', formatExperimentValue(value, definition, { signed })); span.title = rawValueTitle(value, definition); return span;
  }
  function renderResults(focusId = null) {
    if (!detail) return;
    const result = pairedView(detail, partition, metric), report = detail.report || {}, definition = result.metric;
    const header = h('header', 'experiment-result-heading'); header.append(h('span', 'caption', '历史记录'), h('h2', '', detail.study.title), h('p', 'caption', known(detail.study.variable)));
    const controls = h('div', 'experiment-filters');
    const partLabel = h('label', '', '评价分区'), partSelect = h('select'); partSelect.setAttribute('aria-label', '评价分区'); partSelect.id = 'experiment-partition';
    const partitions = detail.partitions || Object.entries(report.partitions || {}).map(([id, cases]) => ({ id, caseCount: cases.length }));
    partitions.forEach(item => { const option = h('option', '', `${partitionLabel(item)} · ${number(item.caseCount)} 初态`); option.value = item.id; partSelect.append(option); });
    partSelect.value = partition; partSelect.addEventListener('change', () => { partition = partSelect.value; renderResults('experiment-partition'); }); partLabel.append(partSelect);
    const metricLabelNode = h('label', '', '物理指标'), metricSelect = h('select'); metricSelect.setAttribute('aria-label', '实验物理指标'); metricSelect.id = 'experiment-metric';
    (detail.metrics || report.metrics || []).forEach(item => { const option = h('option', '', metricLabel(item)); option.value = item.id; metricSelect.append(option); });
    metricSelect.value = metric; metricSelect.addEventListener('change', () => { metric = metricSelect.value; renderResults('experiment-metric'); }); metricLabelNode.append(metricSelect); controls.append(partLabel, metricLabelNode);
    const unit = displayUnit(definition), note = h('p', 'caption experiment-comparison-note', `差值 = 对照 − 基线 · ${definition.direction === 'max' ? '数值越大越好' : '数值越小越好'}${unit ? ' · 单位 ' + unit : ''}`);
    const rows = result.rows.map(row => {
      const missing = h('span', '', `${row.baselineMissing.length} / ${row.treatmentMissing.length}`);
      missing.title = `缺失初态（基线 / 对照）：${row.baselineMissing.join('、') || '无'} / ${row.treatmentMissing.join('、') || '无'}`;
      return [String(row.seed), valueCell(row.baseline, definition), valueCell(row.treatment, definition), valueCell(row.delta, definition, true), missing, row.eligible ? '完整配对' : '缺失 / 不合格'];
    });
    const paired = table(['Seed', result.baselineLabel, result.treatmentLabel, '配对差', '缺失初态', '资格'], rows);
    const summary = h('div', 'experiment-summary');
    const items = [['基线中位', formatExperimentValue(result.baselineSummary.median, definition, { unit: true })], ['对照中位', formatExperimentValue(result.treatmentSummary.median, definition, { unit: true })], ['配对差中位', formatExperimentValue(result.summary.median, definition, { signed: true, unit: true })], ['有效 / 缺失', `${number(result.summary.count)} / ${number(result.summary.missing_count)}`]];
    items.forEach(([label, value]) => { const item = h('div'); item.append(h('span', 'field-label', label), h('strong', '', value)); summary.append(item); });
    const signs = h('p', 'caption', `改善 ${number(result.summary.improved_seed_count)} · 退化 ${number(result.summary.degraded_seed_count)} · 相同 ${number(result.summary.tied_seed_count)}。固定初态在 seed 内汇总，不作为额外训练 seed。`);
    const scrollHint = h('p', 'caption experiment-scroll-hint', '表格可左右滑动，聚焦后可用方向键查看。');
    center.replaceChildren(header, controls, note, summary, scrollHint, paired.wrap, signs);
    renderStages();
    if (focusId) root.querySelector('#' + focusId)?.focus();
  }
  function renderStages() {
    const stages = stageView(detail), section = h('section', 'experiment-stages'), heading = h('div', 'experiment-heading');
    heading.append(h('h3', '', '阶段快照'), h('span', 'caption', `${number(stages.rows.length)} 阶段 · 主分区`));
    section.append(heading, h('p', 'caption', `${metricLabel(stages.metric)} · 先要求完整评价时域。推荐仅在声明的对照条件内筛选，属于事后选择。`));
    const conditions = detail.report?.conditions || [];
    const rows = stages.rows.map(row => {
      const evidence = h('span', '', row.recordedEvidence || row.evidence); evidence.title = row.recordedEvidence ? `${row.recordedEvidence}；当前未验证，归档未附完整权重。` : '当前模型未验证，归档不能直接续训。';
      const step = h('span', 'experiment-step', number(row.step)); step.title = row.id;
      return [conditions.find(item => item.id === row.condition)?.label || row.condition, String(row.seed), step,
        valueCell(row.value, stages.metric), row.qualified ? '完整时域' : '不合格 / 未知', evidence, row.recommended ? '推荐候选' : '—'];
    });
    const stageTable = table(['条件', 'Seed', '捕获步数', displayUnit(stages.metric) + ' RMS', '30秒资格', '参数证据', '筛选'], rows, 'experiment-stage-scroll');
    [...stageTable.body.children].forEach((row, index) => { if (stages.rows[index].recommended) row.classList.add('is-recommended'); });
    section.append(stageTable.wrap); center.append(section);
  }
  function renderEvidence() {
    right.replaceChildren();
    const heading = h('h2', '', '来源与证据'), identity = h('dl', 'experiment-facts');
    const facts = [['来源', '历史归档 · 只读'], ['共同起点', known(detail.study.startingPoint)], ['每次步数', number(detail.study.stepsPerRun)], ['训练 seed', number(detail.study.seedCount)], ['当前模型', '未验证']];
    facts.forEach(([label, value]) => { const row = h('div'); row.append(h('dt', '', label), h('dd', '', value)); identity.append(row); });
    const digest = detail.study.startingPoint?.parameterDigest || detail.study.startingPoint?.checkpointSha256;
    if (digest) { const row = h('div'), value = h('dd', '', digest.slice(0, 12)); value.title = digest; row.append(h('dt', '', '起点参数 SHA'), value); identity.append(row); }
    const candidate = (detail.snapshots || []).find(item => item.id === detail.selection?.selectedId);
    const capability = h('section', 'experiment-capability'); capability.append(h('h3', '', '阶段模型'));
    if (candidate) {
      capability.append(h('p', '', `${known(candidate.condition)} · seed ${candidate.seed}`), h('p', 'experiment-candidate-step', number(candidate.step) + ' 步'), h('p', 'caption', evidenceLabel(candidate.parameterEvidence)));
      if (candidate.recordedParameterEvidence) capability.append(h('p', 'caption', '另有历史证据：' + evidenceLabel(candidate.recordedParameterEvidence)));
    } else capability.append(h('p', 'caption', '没有满足当前筛选合同的候选。'));
    capability.append(h('p', 'caption', '公开归档未附完整权重；记录时证据不代表当前兼容性。'));
    const recorded = detail.recordedParameterEvidence;
    if (recorded) { const evidence = h('div', 'experiment-recorded-evidence'); evidence.append(h('span', 'field-label', '另存历史候选'), h('p', '', recorded.snapshotId), h('p', 'caption', evidenceLabel(recorded) + ' · 当前未验证')); capability.append(evidence); }
    const actions = h('div', 'preview-actions'); ['实时预览', '从此继续'].forEach(label => { const button = h('button', 'button', label); button.type = 'button'; button.disabled = true; button.title = '需要定位完整模型并通过对应适配器的实时验证。'; actions.append(button); }); capability.append(actions);
    const assets = h('section', 'experiment-assets'); assets.append(h('h3', '', '报告与已有回放'));
    const imageBox = h('figure', 'experiment-image-box'), image = h('img'), imageStatus = h('p', 'caption'), imageRetry = h('button', 'quiet-button', '重试图片');
    imageBox.hidden = true; image.decoding = 'async'; imageStatus.setAttribute('role', 'status'); imageRetry.hidden = true; imageRetry.type = 'button'; let selectedAsset = null;
    const loadImage = asset => { selectedAsset = asset; imageBox.hidden = false; image.hidden = true; imageRetry.hidden = true; imageStatus.textContent = '正在读取历史图片…'; image.alt = detail.study.title + ' · ' + asset.label; image.src = assetURL(detail, asset.id); };
    image.addEventListener('load', () => { image.hidden = false; imageStatus.textContent = '历史记录 · ' + known(selectedAsset?.label); });
    image.addEventListener('error', () => { image.hidden = true; imageStatus.textContent = '历史图片读取失败，可重试。'; imageRetry.hidden = false; });
    imageRetry.addEventListener('click', () => { if (selectedAsset) loadImage(selectedAsset); });
    const full = h('a', 'quiet-button', '打开原图'); full.target = '_blank'; full.rel = 'noopener';
    image.addEventListener('load', () => { full.href = image.src; });
    imageBox.append(image, imageStatus, imageRetry, full);
    (detail.assets || []).forEach(asset => {
      if (asset.contentType?.startsWith('image/')) { const button = h('button', 'quiet-button experiment-asset', asset.label); button.type = 'button'; button.addEventListener('click', () => loadImage(asset)); assets.append(button); }
      else { const link = h('a', 'quiet-button experiment-asset', asset.label); link.href = assetURL(detail, asset.id); link.target = '_blank'; link.rel = 'noopener'; assets.append(link); }
    });
    assets.append(imageBox);
    const provenance = h('details', 'experiment-provenance'), summary = h('summary', '', '数据版本'); provenance.append(summary, h('p', 'caption', '结果版本 ' + detail.revision), h('p', 'caption', '未知值保留为空缺。统计为 seed 级描述结果，不自动推断显著性或鲁棒收敛。'));
    if (detail.warnings?.length) provenance.append(h('p', 'caption', detail.warnings.map(item => item.message || item.code).join('；')));
    right.append(heading, identity, capability, assets, provenance);
  }
  async function loadDetail(item) {
    selectedId = item.id; const token = ++generation; detailController?.abort(); detailController = new AbortController();
    detail = null; detailBusy = true; renderList(); center.replaceChildren(h('p', 'experiment-empty', '正在读取历史实验…')); center.setAttribute('aria-busy', 'true'); right.replaceChildren();
    const query = new URLSearchParams({ studyId: item.id }); if (item.revision) query.set('revision', item.revision);
    try {
      const data = await read('/api/workbench/v1/experiment?' + query, { signal: detailController.signal });
      if (token !== generation || !active || destroyed) return;
      detail = data; partition = data.partitions?.some(item => item.id === 'primary') ? 'primary' : data.partitions?.[0]?.id || 'primary'; metric = initialMetric(data);
      renderResults(); renderEvidence();
    } catch (error) {
      if (token !== generation || !active || destroyed) return;
      const message = error.status === 409 ? '历史来源已更新，请刷新实验列表。' : '实验读取失败：' + error.message;
      const retry = h('button', 'button', error.status === 409 ? '刷新列表' : '重试实验'); retry.type = 'button'; retry.addEventListener('click', () => error.status === 409 ? loadList() : loadDetail(item));
      center.replaceChildren(h('p', 'experiment-empty', message), retry);
    } finally { if (token === generation) { detailBusy = false; center.setAttribute('aria-busy', 'false'); } }
  }
  async function loadList() {
    const token = ++listGeneration; listController?.abort(); const controller = new AbortController(); listController = controller; listBusy = true; state('正在读取历史记录…', true);
    try {
      const data = await read('/api/workbench/v1/experiments?offset=0&limit=20', { signal: controller.signal });
      if (!active || destroyed || token !== listGeneration || controller.signal.aborted) return;
      list = data; listBusy = false; renderList(); state(`${number(data.items?.length || 0)} 份历史实验 · 不启动训练`);
      const selected = data.items?.find(item => item.id === selectedId) || data.items?.[0];
      if (selected) await loadDetail(selected); else showEmpty('尚无登记的历史实验。');
    } catch (error) { if (active && !destroyed && token === listGeneration && !controller.signal.aborted) state('历史列表读取失败：' + error.message + '。可刷新重试。'); }
    finally { if (token === listGeneration) { listBusy = false; if (active && !destroyed) { listProgress.hidden = true; refresh.disabled = false; } } }
  }
  refresh.addEventListener('click', loadList); showEmpty();
  return {
    activate() { active = true; if (!list) loadList(); else if (!detail && !detailBusy) { const selected = list.items?.find(item => item.id === selectedId); if (selected) loadDetail(selected); } },
    deactivate() { active = false; generation++; listGeneration++; listController?.abort(); detailController?.abort(); detailBusy = false; listBusy = false; },
    destroy() { destroyed = true; this.deactivate(); },
  };
}
