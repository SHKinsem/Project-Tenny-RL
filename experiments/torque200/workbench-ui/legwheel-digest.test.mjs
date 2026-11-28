import assert from 'node:assert/strict';
import { createHash, webcrypto } from 'node:crypto';
import test from 'node:test';
import { assetSha256 } from './legwheel-digest.mjs';

test('private HTTP and HTTPS imports produce the same SHA-256 for local file bytes', async () => {
  for (const length of [0, 3, 55, 56, 63, 64, 65, 120, 255, 4096, 1000000]) {
    const data = Uint8Array.from({length: length + 2}, (_, index) => index % 251).subarray(2);
    const expected = createHash('sha256').update(data).digest('hex');
    assert.equal(await assetSha256(data, null), expected);
    assert.equal(await assetSha256(data.slice().buffer, webcrypto.subtle), expected);
  }
});
