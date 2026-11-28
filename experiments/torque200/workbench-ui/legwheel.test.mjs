import test from 'node:test';
import assert from 'node:assert/strict';
import { webcrypto, createHash } from 'node:crypto';
import { checkLocalAssets, evaluationSummary, experimentFlow, matchAssetFiles, resolvePolicySelection } from './legwheel.mjs';

test('saved balance test separates training steps, control steps, simulation time and reason', () => {
  const report = { training: { steps: 16 }, evaluation: { terminated: true, terminationReason: 'pitch_limit',
    simulatedSeconds: .32, requestedControlSteps: 600, controlSteps: 32 } };
  assert.deepEqual(evaluationSummary(report), { early: true, outcome: '机身前后倾斜超过限制，评估提前结束。',
    seconds: '0.32', steps: '32', planned: '600', training: '16' });
  assert.deepEqual(evaluationSummary({ evaluation: { terminated: false, controlSteps: 220, requestedControlSteps: 220,
    simulatedSeconds: 2.2 } }), { early: false, outcome: '机器人跑完了本次评估。', seconds: '2.2', steps: '220', planned: '220', training: null });
  assert.equal(evaluationSummary({ training: { steps: 16 } }), null);
});

function sample(path, contents) {
  const payload = new TextEncoder().encode(contents);
  const file = {
    size: payload.byteLength,
    webkitRelativePath: path,
    async arrayBuffer() { return payload.buffer; },
  };
  return { file, bytes: payload.byteLength, sha256: createHash('sha256').update(payload).digest('hex') };
}
const xml = sample('作者项目/assets/robot.xml', '<mujoco/>');
const stl = sample('作者项目/assets/meshes/robot.STL', '真几何');
const expected = [
  { path: 'assets/robot.xml', bytes: xml.bytes, sha256: xml.sha256 },
  { path: 'assets/meshes/robot.STL', bytes: stl.bytes, sha256: stl.sha256 },
];
const files = [xml.file, stl.file];

test('finds exactly one complete relative asset tree', () => {
  assert.deepEqual(matchAssetFiles(expected, files).map(match => match.file), files);
  const renamed = files.map(file => ({ ...file, webkitRelativePath: file.webkitRelativePath.replace('作者项目/assets/', '原版资产/') }));
  assert.deepEqual(matchAssetFiles(expected, renamed).map(match => match.file), renamed);
  assert.throws(() => matchAssetFiles(expected, [xml.file, { ...stl.file, webkitRelativePath: 'other/assets/meshes/robot.STL' }]), /缺少完整模板/);
  const duplicated = files.map(file => ({ ...file, webkitRelativePath: file.webkitRelativePath.replace('作者项目', 'copy') }));
  assert.throws(() => matchAssetFiles(expected, [...files, ...duplicated]), /多份完整模板/);
});

test('verifies file bytes and output contains only manifest fields in both secure and HTTP contexts', async () => {
  const progress = [];
  for (const subtle of [webcrypto.subtle, null]) {
    const checked = await checkLocalAssets(expected, files, { subtle, onFile: (...item) => progress.push(item) });
    assert.deepEqual(checked, expected);
  }
  assert.deepEqual(progress, [
    ['assets/robot.xml', 0, 2], ['assets/meshes/robot.STL', 1, 2],
    ['assets/robot.xml', 0, 2], ['assets/meshes/robot.STL', 1, 2],
  ]);
  await assert.rejects(checkLocalAssets(expected, [sample(xml.file.webkitRelativePath, '<robot />').file, stl.file], { subtle: null }), /哈希/);
  await assert.rejects(checkLocalAssets(expected, [sample(xml.file.webkitRelativePath, '<model/>').file, stl.file], { subtle: null }), /大小/);
});

test('draft selection and saved strategy versions remain independent', () => {
  const original = { id: 'original', source: 'original' };
  const custom = { id: 'registered-mock', source: 'registered', fingerprint: 'current' };
  const catalog = [original, custom];
  assert.deepEqual(resolvePolicySelection(catalog, original.id), { scope: 'draft', module: original });
  assert.deepEqual(resolvePolicySelection(catalog, original.id, { draftId: custom.id }), { scope: 'draft', module: custom });
  assert.deepEqual(resolvePolicySelection(catalog, original.id, { draftId: 'unknown' }), { scope: 'draft', module: null });
  assert.deepEqual(resolvePolicySelection(catalog, original.id, { draftId: custom.id, expectedFingerprint: 'saved' }),
    { scope: 'draft', module: null });
  assert.deepEqual(resolvePolicySelection(catalog, original.id, { draftId: custom.id, expectedFingerprint: 'current' }),
    { scope: 'draft', module: custom });
  const saved = { ...custom, fingerprint: 'saved' };
  assert.deepEqual(resolvePolicySelection(catalog, original.id, {
    experimentId: 'previous', experiment: { policyModule: saved }, draftId: original.id,
  }), { scope: 'saved', module: saved });
  assert.deepEqual(resolvePolicySelection(catalog, original.id, { experimentId: 'loading', draftId: custom.id }),
    { scope: 'saved', module: null });
});

function savedFlow(importStatus, verifyStatus, trainStatus, progress = null, report = null) {
  return experimentFlow({
    experimentId: 'saved',
    experiment: { stages: {
      import: { status: importStatus }, verify: { status: verifyStatus },
      train: { status: trainStatus, progress, report },
    } },
  });
}

test('new drafts start at model setup and an unread saved ID never masquerades as a draft', () => {
  assert.deepEqual(experimentFlow(), {
    current: 'setup', statuses: { setup: 'ready', import: 'idle', verify: 'idle', train: 'idle', evaluation: 'idle' },
  });
  assert.equal(experimentFlow({ experimentId: 'loading' }).current, null);
});

test('persisted success and failure control which real experiment step opens', () => {
  assert.equal(savedFlow('failed', 'idle', 'idle').current, 'import');
  assert.deepEqual(savedFlow('succeeded', 'failed', 'idle'), {
    current: 'verify', statuses: { setup: 'succeeded', import: 'succeeded', verify: 'failed', train: 'idle', evaluation: 'idle' },
  });
  assert.equal(savedFlow('succeeded', 'succeeded', 'idle').statuses.train, 'ready');
  assert.equal(savedFlow('succeeded', 'succeeded', 'running', { stage: 'saving' }).current, 'train');
  assert.equal(savedFlow('succeeded', 'succeeded', 'failed').statuses.evaluation, 'idle');
});

test('reloading and evaluation follow the reported worker phase and never invent closed-loop results', () => {
  for (const stage of ['reloading', 'evaluating', 'complete']) {
    const flow = savedFlow('succeeded', 'succeeded', 'running', { stage });
    assert.equal(flow.current, 'evaluation');
    assert.equal(flow.statuses.train, 'succeeded');
    assert.equal(flow.statuses.evaluation, 'running');
  }
  assert.equal(savedFlow('succeeded', 'succeeded', 'succeeded').statuses.evaluation, 'unavailable');
  const complete = savedFlow('succeeded', 'succeeded', 'succeeded', null, { evaluation: { controlSteps: 32, terminated: true } });
  assert.equal(complete.current, 'evaluation');
  assert.equal(complete.statuses.evaluation, 'succeeded');
});
