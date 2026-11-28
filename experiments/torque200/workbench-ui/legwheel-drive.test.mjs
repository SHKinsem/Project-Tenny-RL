import test from 'node:test';
import assert from 'node:assert/strict';
import { driveAxesForKeys, driveAxesForPointer, scaleDriveAxes } from './legwheel-drive.mjs';

test('W/S and A/D map to the original signed directions and return to zero when released', () => {
  const pressed = new Set(['KeyW', 'KeyA']);
  assert.deepEqual(driveAxesForKeys(pressed), { forward: 1, yaw: 1 });
  pressed.delete('KeyA');
  assert.deepEqual(driveAxesForKeys(pressed), { forward: 1, yaw: 0 });
  pressed.delete('KeyW');
  assert.deepEqual(driveAxesForKeys(pressed), { forward: 0, yaw: 0 });
  assert.deepEqual(driveAxesForKeys(new Set(['KeyS', 'KeyD'])), { forward: -1, yaw: -1 });
  assert.deepEqual(driveAxesForKeys(new Set(['KeyW', 'KeyS', 'KeyA', 'KeyD'])), { forward: 0, yaw: 0 });
});

test('pointer dead zone and diagonal clamp fit a circular mobile joystick', () => {
  const bounds = { left: 100, top: 100, width: 100, height: 100 };
  assert.deepEqual(driveAxesForPointer(153, 152, bounds), { forward: 0, yaw: 0 });
  const top = driveAxesForPointer(150, 100, bounds);
  assert.equal(top.forward, 1);
  assert.ok(top.yaw === 0);
  const diagonal = driveAxesForPointer(200, 200, bounds);
  assert.ok(diagonal.forward < 0 && diagonal.yaw < 0);
  assert.ok(Math.abs(Math.hypot(diagonal.forward, diagonal.yaw) - 1) < 1e-10);
});

test('normalized axes use real asymmetric speed limits and never exceed them', () => {
  const limits = { forward: [-.4, .7], yaw: [-1.1, 1.5] };
  assert.deepEqual(scaleDriveAxes({ forward: -1, yaw: 1 }, limits), { forward: -.4, yaw: 1.5 });
  assert.deepEqual(scaleDriveAxes({ forward: 2, yaw: -2 }, limits), { forward: .7, yaw: -1.1 });
  assert.deepEqual(scaleDriveAxes({ forward: 0, yaw: 0 }, limits), { forward: 0, yaw: 0 });
  assert.deepEqual(scaleDriveAxes({ forward: 1, yaw: -1 }, { forward: [-.7, .3336], yaw: [-.5366, 1] }),
    { forward: .3336, yaw: -.5366 });
});
