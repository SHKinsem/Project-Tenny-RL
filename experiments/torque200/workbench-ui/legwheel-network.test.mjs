import test from 'node:test';
import assert from 'node:assert/strict';
import { adjacentConnections, describeActorTopology, hiddenNeuronSlots, layoutNetworkColumns } from './legwheel-network.mjs';

const modelInterface = {
  observation: { actor: { fields: Array.from({ length: 26 }, (_, index) => ({ index, label: '原版观测 ' + index, unit: 'rad/s' })) } },
  action: { fields: Array.from({ length: 4 }, (_, index) => ({ index, label: '原版动作 ' + index, unit: '1' })) },
};
function networkWith(widths) {
  const layers = widths.map((size, index) => ({
    index, kind: index ? 'dense' : 'input', size, activation: index === 0 ? null : index === widths.length - 1 ? 'linear' : 'silu',
  }));
  const edges = widths.slice(1).map((size, index) => ({ from: index, to: index + 1, kind: 'dense', parameters: (widths[index] + 1) * size }));
  const outputGroups = [
    { id: 'location', label: '位置参数', start: 0, count: 4, activation: 'tanh', usedByDeployment: true },
    { id: 'scale', label: '尺度参数', start: 4, count: 4, activation: 'softplus', usedByDeployment: false },
  ];
  return { schemaVersion: 1, actor: { layers, edges, outputGroups } };
}

test('describes every original actor node using its indexed contract and the real parameter count', () => {
  const topology = describeActorTopology(networkWith([26, 64, 64, 8]), modelInterface);
  assert.deepEqual(topology.layers.map(layer => layer.nodes.length), [26, 64, 64, 8, 4]);
  assert.deepEqual(topology.layers.map(layer => layer.x), [258, 397, 545, 700, 875]);
  assert.equal(topology.hiddenCount, 128);
  assert.equal(topology.parameterCount, 6408);
  assert.equal(topology.layers[0].nodes[25].title, '原版观测 25');
  assert.equal(topology.layers[0].nodes[25].field.unit, 'rad/s');
  assert.equal(topology.layers[4].nodes[3].title, '原版动作 3');
});

test('selection covers every adjacent dense edge and only the actual deterministic output head', () => {
  const topology = describeActorTopology(networkWith([26, 64, 64, 8]), modelInterface);
  assert.equal(adjacentConnections(topology, 0, 0).length, 64);
  assert.equal(adjacentConnections(topology, 1, 63).length, 26 + 64);
  assert.equal(adjacentConnections(topology, 2, 0).length, 64 + 8);
  assert.equal(adjacentConnections(topology, 3, 2).length, 64 + 1);
  assert.equal(adjacentConnections(topology, 3, 6).length, 64);
  const [[head, action]] = adjacentConnections(topology, 4, 2);
  assert.equal(head.index, 2);
  assert.equal(action.index, 2);
});

test('the same topology renderer accepts one or three hidden layers with varied widths', () => {
  const one = describeActorTopology(networkWith([26, 18, 8]), modelInterface);
  const three = describeActorTopology(networkWith([26, 9, 40, 31, 8]), modelInterface);
  assert.deepEqual(one.layers.map(layer => layer.nodes.length), [26, 18, 8, 4]);
  assert.deepEqual(three.layers.map(layer => layer.nodes.length), [26, 9, 40, 31, 8, 4]);
  assert.ok(three.width > one.width);
  assert.equal(three.hiddenCount, 9 + 40 + 31);
  assert.equal(adjacentConnections(three, 2, 2).length, 9 + 31);
});

test('identity skip connects only the matching hidden index in both directions', () => {
  const network = networkWith([26, 64, 64, 8]);
  network.actor.edges.push({ from: 1, to: 2, kind: 'skip', parameters: 0, mapping: 'identity', merge: 'preactivation-add' });
  const topology = describeActorTopology(network, modelInterface);
  assert.equal(topology.skips.length, 1);
  assert.equal(topology.parameterCount, 6408);
  for (const [layer, expectedCount] of [[1, 91], [2, 73]]) {
    const links = adjacentConnections(topology, layer, 13);
    assert.equal(links.length, expectedCount);
    const [[from, to]] = links.filter(link => link[2] === 'skip');
    assert.deepEqual([from.layer, from.index, to.layer, to.index], [1, 13, 2, 13]);
  }
  assert.ok(adjacentConnections(topology, 0, 13).every(link => link[2] !== 'skip'));
});

test('unrecognized operations do not become dense or identity links', () => {
  const network = networkWith([26, 16, 18, 8]);
  network.actor.edges.push({ from: 1, to: 2, kind: 'skip', parameters: 0, mapping: 'identity', merge: 'preactivation-add' });
  network.actor.edges.push({ from: 0, to: 2, kind: 'unknown-test-op' });
  let topology = describeActorTopology(network, modelInterface);
  assert.equal(topology.skips.length, 0);
  assert.equal(topology.parameterCount, null);
  assert.deepEqual(topology.unsupported, ['skip', 'unknown-test-op']);
  network.actor.layers[1].kind = 'unknown-test-layer';
  topology = describeActorTopology(network, modelInterface);
  assert.equal(topology.layers[1].nodes.length, 0);
  assert.deepEqual(adjacentConnections(topology, 1, 0), []);
  assert.ok(topology.unsupported.includes('unknown-test-layer'));
});

test('256-neuron layers keep the true dimensions and skip structure in compact view', () => {
  const network = networkWith([26, 256, 256, 8]);
  network.actor.edges.push({ from: 1, to: 2, kind: 'skip', parameters: 0, mapping: 'identity', merge: 'preactivation-add' });
  const topology = describeActorTopology(network, modelInterface);
  assert.deepEqual(topology.layers.map(layer => layer.size), [26, 256, 256, 8, 4]);
  assert.deepEqual(topology.layers.map(layer => layer.compact), [false, true, true, false, false]);
  assert.equal(topology.hiddenCount, 512);
  assert.equal(topology.parameterCount, 74760);
  assert.equal(topology.skips.length, 1);
  assert.equal(adjacentConnections(topology, 0, 0).length, 256);
});

test('all visible nodes within each hidden layer use one vertical column', () => {
  const topology = describeActorTopology(networkWith([26, 18, 64, 256, 8]), modelInterface);
  const columns = layoutNetworkColumns(topology);
  assert.deepEqual([...columns[1].visible.keys()], Array.from({ length: 18 }, (_, index) => index));
  assert.deepEqual([...columns[2].visible.keys()], [0, 1, 2, 3, 4, 5, 6, 7, 8, 55, 56, 57, 58, 59, 60, 61, 62, 63]);
  assert.equal(columns[2].gaps.length, 1);
  for (const layer of columns.slice(1, 4)) {
    const positions = [...layer.visible.values()];
    assert.ok(positions.every(point => point.x === positions[0].x));
    assert.ok(positions.every((point, index) => index === 0 || point.y > positions[index - 1].y));
  }
});

test('paging covers every real index once and keeps hidden columns bounded', () => {
  const size = 512;
  const pageSize = hiddenNeuronSlots(size, 0).filter(Number.isInteger).length;
  const pages = Array.from({ length: Math.ceil(size / pageSize) }, (_, index) => hiddenNeuronSlots(size, index));
  assert.deepEqual(pages.flat().filter(Number.isInteger), Array.from({ length: size }, (_, index) => index));
  assert.ok(pages.every(page => page.length <= pageSize + 2));
  const topology = describeActorTopology(networkWith([26, size, size, 8]), modelInterface);
  const columns = layoutNetworkColumns(topology, new Map([[1, 3]]));
  assert.deepEqual([...columns[1].visible.keys()], pages[3].filter(Number.isInteger));
  assert.equal(columns[1].gaps.length, 2);
  assert.equal(columns[2].gaps.length, 1);
});
