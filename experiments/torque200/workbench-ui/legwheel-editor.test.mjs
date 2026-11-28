import test from 'node:test';
import assert from 'node:assert/strict';
import { clonePolicyDraft, describePolicyDraft, draftActorNetwork, draftDeclaration, removeDraftLayer } from './legwheel-editor.mjs';

function moduleFixture() {
  return {
    id: 'example-module', label: '已有模块', source: 'user',
    actor: {
      layers: [26, 32, 32, 32, 8].map((size, index) => ({
        index, size, kind: index ? 'dense' : 'input', activation: index === 4 ? 'linear' : index ? 'silu' : null,
      })),
      edges: [{ from: 1, to: 3, kind: 'skip', mapping: 'identity', merge: 'preactivation-add' }],
    },
  };
}

test('a cloned draft retains stable skip identities when an unrelated hidden layer is removed', () => {
  const module = moduleFixture(), draft = clonePolicyDraft(module);
  assert.equal(draft.id, '');
  assert.equal(draft.label, '');
  assert.deepEqual(draft.skips, [{ from: 'layer-1', to: 'layer-3' }]);
  assert.equal(removeDraftLayer(draft, 'layer-1'), false);
  assert.equal(removeDraftLayer(draft, 'layer-2'), true);
  assert.deepEqual(draft.hidden.map(layer => layer.key), ['layer-1', 'layer-3']);
  assert.deepEqual(draft.skips, [{ from: 'layer-1', to: 'layer-3' }]);
  draft.id = 'another-module'; draft.label = '新策略';
  assert.deepEqual(draftDeclaration(draft).declaration, {
    schemaVersion: 1, id: 'another-module', label: '新策略', inputSize: 26,
    layers: [{ size: 32, activation: 'silu' }, { size: 32, activation: 'silu' }, { size: 8, activation: 'linear' }],
    skips: [{ from: 1, to: 2 }],
  });
  assert.equal(module.actor.layers.length, 5);
});

test('a width change flags the existing skip and blocks saving without silently reattaching it', () => {
  const draft = clonePolicyDraft(moduleFixture());
  draft.id = 'changed-width'; draft.label = '修改宽度';
  draft.hidden[2].size = 31;
  assert.deepEqual(draft.skips, [{ from: 'layer-1', to: 'layer-3' }]);
  assert.equal(draftDeclaration(draft).declaration, null);
  assert.match(describePolicyDraft(draft).errors.join(' '), /等宽/);
  assert.ok(draftActorNetwork(draft).actor.edges.every(edge => edge.kind !== 'skip'));
  draft.hidden[2].size = 32;
  assert.deepEqual(draftDeclaration(draft).declaration.skips, [{ from: 1, to: 3 }]);
  assert.equal(draftActorNetwork(draft).actor.edges.filter(edge => edge.kind === 'skip').length, 1);
});

test('missing identity blocks saving quietly and unrecognized operations are excluded from editing', () => {
  const module = moduleFixture(), draft = clonePolicyDraft(module);
  assert.equal(draftDeclaration(draft).declaration, null);
  assert.deepEqual(draftDeclaration(draft).visibleErrors, []);
  module.actor.edges[0].merge = 'unknown';
  assert.equal(clonePolicyDraft(module), null);
});
