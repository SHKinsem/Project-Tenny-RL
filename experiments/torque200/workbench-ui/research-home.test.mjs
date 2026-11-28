import test from 'node:test';
import assert from 'node:assert/strict';
import { nextExperimentAction } from './research-home.mjs';

test('a recent experiment links to work supported by its persisted stages', () => {
  const action = (importStatus, verify, train) => nextExperimentAction({
    stages: { import: {status: importStatus}, verify: {status: verify}, train: {status: train} },
  });
  assert.equal(action('running', 'idle', 'idle'), '正在导入模型');
  assert.equal(action('succeeded', 'idle', 'idle'), '检查原版策略');
  assert.equal(action('succeeded', 'succeeded', 'idle'), '继续训练');
  assert.equal(action('succeeded', 'succeeded', 'failed'), '训练与评估失败');
  assert.equal(action('succeeded', 'succeeded', 'succeeded'), '查看结果');
  assert.equal(nextExperimentAction({}), '查看实验状态');
});
