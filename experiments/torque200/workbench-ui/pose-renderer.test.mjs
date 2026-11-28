import assert from 'node:assert/strict';
import test from 'node:test';
import { browserGroundPosition, decodePoseScene } from './pose-renderer.mjs';

function triangle() {
  const positions = Buffer.alloc(36);
  const indices = Buffer.alloc(12);
  [0, 0, 0, .125, 0, 0, 0, .125, 0].forEach((value, i) => positions.writeFloatLE(value, i * 4));
  [0, 1, 2].forEach((value, i) => indices.writeUInt32LE(value, i * 4));
  return {name: 'root_geom', gray: .75, vertexCount: 3, indexCount: 3,
    vertices: positions.toString('base64'), indices: indices.toString('base64')};
}

const scene = meshes => ({schemaVersion: 1, upAxis: 'z', meshes});

test('decodes the little-endian MuJoCo view mesh protocol', () => {
  const [mesh] = decodePoseScene(scene([triangle()]));
  assert.deepEqual([...mesh.positions], [0, 0, 0, .125, 0, 0, 0, .125, 0]);
  assert.deepEqual([...mesh.triangles], [0, 1, 2]);
});

test('rejects invalid counts, vertex values, duplicate names and out-of-range triangle indices', () => {
  const mesh = triangle();
  assert.throws(() => decodePoseScene(scene([mesh, mesh])), /描述无效/);
  assert.throws(() => decodePoseScene(scene([{...mesh, vertexCount: 500_000}])), /描述无效/);
  assert.throws(() => decodePoseScene(scene([{...mesh, indices: 'AA=='}])), /长度不匹配/);
  const vertices = Buffer.from(mesh.vertices, 'base64');
  vertices.writeFloatLE(NaN, 0);
  assert.throws(() => decodePoseScene(scene([{...mesh, vertices: vertices.toString('base64')}])), /顶点或索引无效/);
  const indices = Buffer.from(mesh.indices, 'base64');
  indices.writeUInt32LE(mesh.vertexCount, 0);
  assert.throws(() => decodePoseScene(scene([{...mesh, indices: indices.toString('base64')}])), /顶点或索引无效/);
});

test('drive ground follows the camera by complete world-grid cells at the measured floor elevation', () => {
  assert.deepEqual(browserGroundPosition(undefined, 5, -4), [0, 0, 0]);
  assert.deepEqual(browserGroundPosition(-.001, 2.13, -7.28), [2.1, -7.3, -.001]);
  assert.deepEqual(browserGroundPosition(-.001, 2.14, -7.31), [2.1, -7.3, -.001]);
  const output = [0, 0, 0];
  assert.equal(browserGroundPosition(-.001, 3.16, -7.28, output), output);
  assert.deepEqual(output, [3.2, -7.3, -.001]);
  assert.throws(() => browserGroundPosition(NaN), /地面坐标无效/);
});
