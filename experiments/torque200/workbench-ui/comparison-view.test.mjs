import test from 'node:test';
import assert from 'node:assert/strict';
import { comparisonValue, decodeComparisonReplay, frameAtTime } from './comparison-view.mjs';

function lane(policyId, times) {
  const stride = 87, bytes = Buffer.alloc(times.length * stride * 4);
  for (const [frame, time] of times.entries()) bytes.writeFloatLE(time, frame * stride * 4);
  return { policyId, frameCount: times.length, frameStride: stride, frames: bytes.toString('base64') };
}
const fixture = (lanes = [lane('weak', [0, .05]), lane('mature', [0, .05, .10])]) => ({
  schemaVersion: 1, caseId: 'nominal', durationSeconds: .10, sampleHz: 20, cameraTarget: [0, 0, .24], lanes,
});

test('uses one time cursor and freezes a lane at its actual terminal frame', () => {
  const replay = decodeComparisonReplay(fixture(), 'nominal');
  assert.equal(frameAtTime(replay.lanes[0], .04), 0);
  assert.equal(frameAtTime(replay.lanes[0], .05), 87);
  assert.equal(frameAtTime(replay.lanes[1], .05), 87);
  assert.equal(frameAtTime(replay.lanes[0], .10), 174);
  assert.equal(frameAtTime(replay.lanes[1], .10), 87);
});

test('rejects late case responses, inconsistent timestamps and short frame payloads', () => {
  assert.throws(() => decodeComparisonReplay(fixture(), 'heldout-plus'), /不匹配/);
  assert.throws(() => decodeComparisonReplay(fixture([lane('mature', [0, .10]), lane('weak', [0, 0])]), 'nominal'), /轨迹时间/);
  const data = fixture();
  data.lanes[0].frames = 'AAAA';
  assert.throws(() => decodeComparisonReplay(data, 'nominal'), /轨迹长度/);
});

test('keeps signs and SI source units at the display boundary', () => {
  assert.equal(comparisonValue(.002402, 'last10sDriftM'), '2.402 mm');
  assert.equal(comparisonValue(-.007002, 'last10sDriftM', true), '-7.002 mm');
  assert.equal(comparisonValue(Math.PI / 180, 'pitchRmsRad', true), '+1.000 °');
  assert.equal(comparisonValue(null, 'survivalSeconds'), '—');
});
