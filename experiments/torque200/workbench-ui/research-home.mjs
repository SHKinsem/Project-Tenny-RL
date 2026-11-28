const RECENT = '/api/workbench/v1/legwheel?view=recent';
const stages = [['import', '导入模型'], ['verify', '检查原版策略'], ['train', '训练与评估']];

export function nextExperimentAction(record) {
  const state = record?.stages;
  for (const [key, title] of stages) {
    if (state?.[key]?.status === 'failed') return title + '失败';
    if (state?.[key]?.status === 'running') return '正在' + title;
  }
  if (state?.train?.status === 'succeeded') return '查看结果';
  if (state?.verify?.status === 'succeeded') return '继续训练';
  if (state?.import?.status === 'succeeded') return '检查原版策略';
  return '查看实验状态';
}

function recordLink(record) {
  const link = document.createElement('a');
  link.className = 'research-record';
  link.href = '/legwheel?' + new URLSearchParams({ experimentId: record.id });
  const name = document.createElement('strong');
  name.textContent = record.policyModule?.label || 'LegWheel 实验';
  const meta = document.createElement('small');
  const created = new Date(record.createdAt);
  meta.textContent = Number.isFinite(created.valueOf()) ? created.toLocaleString('zh-CN', {month:'long', day:'numeric', hour:'2-digit', minute:'2-digit', hour12:false}) : '创建时间未知';
  link.title = '实验 ' + record.id;
  const action = document.createElement('span');
  action.textContent = nextExperimentAction(record);
  const arrow = document.createElement('i');
  arrow.textContent = '↗'; arrow.setAttribute('aria-hidden', 'true');
  action.append(arrow);
  link.append(name, meta, action);
  return link;
}

export function createResearchHome({ records, status, refreshButton, read }) {
  let active = false, request, timer;

  function cancel() {
    clearTimeout(timer);
    request?.abort();
  }
  async function refresh() {
    cancel();
    if (!active || document.hidden) return;
    const controller = new AbortController();
    request = controller;
    refreshButton.disabled = true;
    try {
      const result = await read(RECENT, { signal: controller.signal });
      if (controller.signal.aborted) return;
      if (!Array.isArray(result?.experiments)) throw new Error('实验列表格式无效');
      const rows = result.experiments.filter(row => /^[a-f0-9]{32}$/.test(row?.id));
      rows.sort((a, b) => Number(b.id === result.activeExperimentId) - Number(a.id === result.activeExperimentId));
      const links = rows.map(recordLink);
      const content = links.slice(0, 4);
      if (links.length > 4) {
        const more = document.createElement('details'), summary = document.createElement('summary');
        summary.textContent = '更早的实验（' + (links.length - 4) + '）';
        more.open = Boolean(records.querySelector('details')?.open);
        more.append(summary, ...links.slice(4)); content.push(more);
      }
      const focused = records.contains(document.activeElement) ? document.activeElement.getAttribute('href') : null;
      records.replaceChildren(...content);
      if (focused) links.find(link => link.getAttribute('href') === focused)?.focus({ preventScroll:true });
      status.textContent = rows.length ? '' : '还没有实验。新建一份实验后，就能在这里继续训练或查看结果。';
      if (result.activeExperimentId) timer = setTimeout(refresh, 5000);
    } catch {
      if (!controller.signal.aborted) status.textContent = records.childElementCount
        ? '实验状态暂未更新，可刷新重试。' : '暂时无法读取实验，请刷新重试。';
    } finally {
      if (request === controller) refreshButton.disabled = false;
    }
  }
  refreshButton.addEventListener('click', refresh);
  document.addEventListener('visibilitychange', () => { if (active) refresh(); });
  return {
    activate() { active = true; refresh(); },
    deactivate() { active = false; cancel(); },
  };
}
