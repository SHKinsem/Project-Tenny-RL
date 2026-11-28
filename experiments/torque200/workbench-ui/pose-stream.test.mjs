import test from 'node:test';
import assert from 'node:assert/strict';
import { readPoseStream } from './pose-stream.mjs';

const scene = { schemaVersion: 1, upAxis: 'z', meshes: [{ name: '机身' }] };
const sample = [1.5, -2.5, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1];
const bytes = Buffer.alloc(sample.length * 4);
sample.forEach((value, index) => bytes.writeFloatLE(value, index * 4));
const pose = { type: 'pose', pose: bytes.toString('base64'), sequence: 10 };
const sceneRecord = { type: 'scene', scene };

function response(records, { chunk = 7, media = 'application/x-ndjson; charset=utf-8' } = {}) {
  const data = new TextEncoder().encode(records.map(record => JSON.stringify(record)).join('\n'));
  let offset = 0;
  const body = new ReadableStream({
    pull(controller) {
      if (offset >= data.length) return controller.close();
      controller.enqueue(data.subarray(offset, offset + chunk));
      offset += chunk;
    },
  });
  return new Response(body, { headers: { 'content-type': media } });
}

test('decodes a single pose and ignores unknown and stale records across split UTF-8', async () => {
  const scenes = [], poses = [];
  const result = await readPoseStream('/stream.pose?generation=7', {
    signal: new AbortController().signal,
    onScene: value => scenes.push(value),
    onPose: value => poses.push(value),
    fetchImpl: async () => response([sceneRecord, { type: 'future' }, { ...pose, optional: true }, pose, { ...pose, sequence: 9 }]),
  });
  assert.equal(result, true);
  assert.deepEqual(scenes, [scene]);
  assert.deepEqual(poses, [Float32Array.from(sample)]);
});

test('abort during scene preparation prevents later pose callbacks', async () => {
  const abort = new AbortController();
  await assert.rejects(readPoseStream('/stream.pose', {
    signal: abort.signal,
    onScene: async () => { abort.abort(); },
    onPose: () => assert.fail('aborted stream delivered a stale frame'),
    fetchImpl: async () => response([sceneRecord, pose], { chunk: 512 }),
  }), { name: 'AbortError' });
});

test('rejects the wrong media type, pose before scene, or a truncated coordinate record', async () => {
  for (const [records, options, error] of [
    [[sceneRecord], { media: 'image/jpeg' }, /姿态流不可用/],
    [[pose], {}, /缺少场景/],
    [[sceneRecord, { ...pose, pose: 'AAAA' }], {}, /大小不匹配/],
  ]) {
    await assert.rejects(readPoseStream('/stream.pose', {
      signal: new AbortController().signal,
      onScene: () => {},
      onPose: () => assert.fail('invalid stream delivered a frame'),
      fetchImpl: async () => response(records, options),
    }), error);
  }
});
