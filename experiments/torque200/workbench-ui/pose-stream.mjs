const MAX_RECORD_LENGTH = 8 * 1024 * 1024;
const VALUES_PER_MESH = 12;

export function decodePose(encoded, meshCount) {
  const byteCount = meshCount * VALUES_PER_MESH * Float32Array.BYTES_PER_ELEMENT;
  if (typeof encoded !== 'string' || encoded.length !== 4 * Math.ceil(byteCount / 3)) {
    throw new Error('姿态坐标大小不匹配。');
  }
  const bytes = Uint8Array.from(atob(encoded), character => character.charCodeAt(0));
  if (bytes.byteLength !== byteCount) throw new Error('姿态坐标大小不匹配。');
  const data = new DataView(bytes.buffer), pose = new Float32Array(meshCount * VALUES_PER_MESH);
  for (let i = 0; i < pose.length; i++) pose[i] = data.getFloat32(i * 4, true);
  return pose;
}

export async function readPoseStream(url, { signal, onScene, onPose, fetchImpl = fetch }) {
  signal.throwIfAborted();
  const response = await fetchImpl(url, {
    signal, cache: 'no-store', headers: { Accept: 'application/x-ndjson' },
  });
  const contentType = response.headers.get('content-type')?.split(';', 1)[0].trim();
  if (!response.ok || contentType !== 'application/x-ndjson' || !response.body) {
    throw new Error(`姿态流不可用（HTTP ${response.status}）`);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder('utf-8', { fatal: true });
  let pending = '', meshCount = 0, latestSequence = -1;
  async function receive(line) {
    signal.throwIfAborted();
    if (!line.trim()) return;
    if (line.length > MAX_RECORD_LENGTH) throw new Error('姿态流记录超出大小限制。');
    const record = JSON.parse(line);
    if (record?.type === 'scene') {
      if (meshCount) throw new Error('姿态流重复发送场景。');
      if (!Array.isArray(record.scene?.meshes) || !record.scene.meshes.length) throw new Error('姿态流缺少场景网格。');
      await onScene(record.scene);
      meshCount = record.scene.meshes.length;
    } else if (record?.type === 'pose') {
      if (!meshCount || !Number.isSafeInteger(record.sequence) || record.sequence < 0) {
        throw new Error('姿态流缺少场景、序号或坐标。');
      }
      if (record.sequence <= latestSequence) return;
      onPose(decodePose(record.pose, meshCount));
      latestSequence = record.sequence;
    }
  }
  try {
    while (true) {
      const { done, value } = await reader.read();
      signal.throwIfAborted();
      pending += done ? decoder.decode() : decoder.decode(value, { stream: true });
      let offset = 0;
      for (let end = pending.indexOf('\n'); end >= 0; end = pending.indexOf('\n', offset)) {
        await receive(pending.slice(offset, end));
        offset = end + 1;
      }
      pending = pending.slice(offset);
      if (pending.length > MAX_RECORD_LENGTH) throw new Error('姿态流记录超出大小限制。');
      if (done) {
        if (pending) await receive(pending);
        return latestSequence >= 0;
      }
    }
  } finally {
    // On malformed data, dispose the network stream as well as the reader.
    void reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}
