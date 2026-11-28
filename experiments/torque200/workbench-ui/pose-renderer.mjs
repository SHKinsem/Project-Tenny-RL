const MAX_MESHES = 16;
const MAX_VERTICES = 200_000;
const MAX_INDICES = 600_000;
const MAX_DIMENSION = 1280;
const VALUES_PER_MESH = 12;

const vertexSource = `#version 300 es
in vec3 a_position;
in vec3 a_normal;
uniform mat4 u_camera;
uniform mat3 u_rotation;
uniform vec3 u_position;
out vec3 v_normal;
void main() {
  v_normal = u_rotation * a_normal;
  gl_Position = u_camera * vec4(u_rotation * a_position + u_position, 1.0);
}`;

const fragmentSource = `#version 300 es
precision mediump float;
uniform float u_gray;
uniform bool u_lit;
in vec3 v_normal;
out vec4 color;
void main() {
  float diffuse = u_lit
    ? 0.52 + 0.48 * max(dot(normalize(v_normal), normalize(vec3(0.4, -0.6, 0.9))), 0.0)
    : 1.0;
  color = vec4(vec3(u_gray * diffuse), 1.0);
}`;

function decodeArray(encoded, length, type) {
  if (typeof encoded !== 'string' || encoded.length !== 4 * Math.ceil(length * 4 / 3)) {
    throw new Error('机器人网格数据长度不匹配');
  }
  const bytes = globalThis.atob(encoded);
  if (bytes.length !== length * 4) throw new Error('机器人网格数据长度不匹配');
  const buffer = new Uint8Array(bytes.length);
  for (let i = 0; i < bytes.length; i++) buffer[i] = bytes.charCodeAt(i);
  const littleEndian = new Uint8Array(new Uint32Array([1]).buffer)[0] === 1;
  if (!littleEndian) {
    const view = new DataView(buffer.buffer);
    for (let i = 0; i < buffer.byteLength; i += 4) {
      view.setUint32(i, view.getUint32(i, true));
    }
  }
  return new type(buffer.buffer);
}

export function decodePoseScene(scene) {
  if (scene?.schemaVersion !== 1 || scene.upAxis !== 'z' || !Array.isArray(scene.meshes)
      || scene.meshes.length < 1 || scene.meshes.length > MAX_MESHES) {
    throw new Error('无法识别机器人网格');
  }
  const names = new Set();
  let verticesTotal = 0;
  let indicesTotal = 0;
  return scene.meshes.map(({name, vertices, indices, vertexCount, indexCount, gray}) => {
    if (typeof name !== 'string' || !name.length || name.length > 64 || names.has(name)
        || !Number.isInteger(vertexCount) || vertexCount < 3 || vertexCount > MAX_VERTICES
        || !Number.isInteger(indexCount) || indexCount < 3 || indexCount > MAX_INDICES || indexCount % 3
        || !Number.isFinite(gray) || gray < 0 || gray > 1) {
      throw new Error('机器人网格描述无效');
    }
    names.add(name);
    verticesTotal += vertexCount;
    indicesTotal += indexCount;
    if (verticesTotal > MAX_VERTICES || indicesTotal > MAX_INDICES) throw new Error('机器人网格超过尺寸上限');
    const positions = decodeArray(vertices, vertexCount * 3, Float32Array);
    const triangles = decodeArray(indices, indexCount, Uint32Array);
    if (!positions.every(value => Number.isFinite(value) && Math.abs(value) <= 1e6)
        || !triangles.every(index => index < vertexCount)) {
      throw new Error('机器人网格顶点或索引无效');
    }
    return {name, gray, positions, triangles};
  });
}

export function browserGroundPosition(groundZ, x = 0, y = 0, output = [0, 0, 0]) {
  if (groundZ !== undefined && (!Number.isFinite(groundZ) || Math.abs(groundZ) > 1e6)) {
    throw new Error('机器人地面坐标无效');
  }
  // Reuse the same grid outside the startup area. Its world-space 10 cm marks
  // stay aligned as the finite display patch moves with the camera.
  output[0] = groundZ === undefined ? 0 : Math.round(x * 10) / 10;
  output[1] = groundZ === undefined ? 0 : Math.round(y * 10) / 10;
  output[2] = groundZ ?? 0;
  return output;
}

function normals(positions, triangles) {
  const result = new Float32Array(positions.length);
  for (let i = 0; i < triangles.length; i += 3) {
    const a = triangles[i] * 3;
    const b = triangles[i + 1] * 3;
    const c = triangles[i + 2] * 3;
    const x = positions[b] - positions[a];
    const y = positions[b + 1] - positions[a + 1];
    const z = positions[b + 2] - positions[a + 2];
    const u = positions[c] - positions[a];
    const v = positions[c + 1] - positions[a + 1];
    const w = positions[c + 2] - positions[a + 2];
    const nx = y * w - z * v;
    const ny = z * u - x * w;
    const nz = x * v - y * u;
    for (const vertex of [a, b, c]) {
      result[vertex] += nx;
      result[vertex + 1] += ny;
      result[vertex + 2] += nz;
    }
  }
  for (let i = 0; i < result.length; i += 3) {
    const length = Math.hypot(result[i], result[i + 1], result[i + 2]);
    if (length > 0) {
      result[i] /= length;
      result[i + 1] /= length;
      result[i + 2] /= length;
    } else {
      result[i + 2] = 1;
    }
  }
  return result;
}

function compile(gl, type, source) {
  const shader = gl.createShader(type);
  if (!shader) throw new Error('无法分配浏览器预览着色器');
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    gl.deleteShader(shader);
    throw new Error('浏览器无法编译预览着色器');
  }
  return shader;
}

function makeProgram(gl) {
  const program = gl.createProgram();
  if (!program) throw new Error('无法分配浏览器预览程序');
  let vertex;
  let fragment;
  try {
    vertex = compile(gl, gl.VERTEX_SHADER, vertexSource);
    fragment = compile(gl, gl.FRAGMENT_SHADER, fragmentSource);
    gl.attachShader(program, vertex);
    gl.attachShader(program, fragment);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error('浏览器无法连接预览着色器');
    return program;
  } catch (error) {
    gl.deleteProgram(program);
    throw error;
  } finally {
    if (vertex) gl.deleteShader(vertex);
    if (fragment) gl.deleteShader(fragment);
  }
}

function groundGrid() {
  const lines = [];
  for (let i = -15; i <= 15; i++) {
    const tick = i * .10;
    lines.push(-1.5, tick, 0, 1.5, tick, 0, tick, -1.5, 0, tick, 1.5, 0);
  }
  return new Float32Array(lines);
}

const originMark = new Float32Array([
  -.12, -.002, .0015, .12, -.002, .0015, .12, .002, .0015,
  -.12, -.002, .0015, .12, .002, .0015, -.12, .002, .0015,
  -.002, -.12, .0015, .002, -.12, .0015, .002, .12, .0015,
  -.002, -.12, .0015, .002, .12, .0015, -.002, .12, .0015,
]);
const identity = new Float32Array([1,0,0, 0,1,0, 0,0,1]);

function setCamera(out, pose, offset, aspect) {
  // Ground geometry stays in world space with either a fixed or root-relative camera.
  const azimuth = 35 * Math.PI / 180;
  const elevation = 18 * Math.PI / 180;
  const px = Math.cos(elevation) * Math.cos(azimuth);
  const py = Math.cos(elevation) * Math.sin(azimuth);
  const pz = Math.sin(elevation);
  const sx = -Math.sin(azimuth);
  const sy = Math.cos(azimuth);
  const ux = -pz * sy;
  const uy = pz * sx;
  const uz = Math.cos(elevation);
  const x = pose[offset];
  const y = pose[offset + 1];
  const z = pose[offset + 2];
  const tx = -(sx * x + sy * y);
  const ty = -(ux * x + uy * y + uz * z);
  const tz = -(px * x + py * y + pz * z + .65);
  const f = 1 / Math.tan(Math.PI / 8);
  const wide = f / aspect;
  const depth = -1.004;
  out.set([
    sx * wide, ux * f, px * depth, -px,
    sy * wide, uy * f, py * depth, -py,
    0, uz * f, pz * depth, -pz,
    tx * wide, ty * f, tz * depth - .02004, -tz,
  ]);
}

/** Owns one dedicated canvas and draws only on a new pose or a visible resize. */
export function createPoseRenderer(canvas, {onError = () => {}, cameraTarget} = {}) {
  let fixedTarget;
  if (cameraTarget !== undefined) {
    if (!Array.isArray(cameraTarget) || cameraTarget.length !== 3
        || !cameraTarget.every(value => Number.isFinite(value) && Math.abs(value) <= 1e6)) {
      throw new Error('固定相机的世界坐标无效');
    }
    fixedTarget = [...cameraTarget];
  }
  const gl = canvas.getContext('webgl2', {alpha: false, antialias: true, powerPreference: 'low-power'});
  if (!gl) throw new Error('浏览器渲染需要 WebGL 2。请切换到服务器图像。');
  const loseContext = gl.getExtension('WEBGL_lose_context');
  let program;
  try {
    program = makeProgram(gl);
  } catch (error) {
    loseContext?.loseContext();
    throw error;
  }
  const positionAttribute = gl.getAttribLocation(program, 'a_position');
  const normalAttribute = gl.getAttribLocation(program, 'a_normal');
  const cameraLocation = gl.getUniformLocation(program, 'u_camera');
  const rotationLocation = gl.getUniformLocation(program, 'u_rotation');
  const positionLocation = gl.getUniformLocation(program, 'u_position');
  const grayLocation = gl.getUniformLocation(program, 'u_gray');
  const litLocation = gl.getUniformLocation(program, 'u_lit');
  const camera = new Float32Array(16);
  const rotation = new Float32Array(9);
  const position = new Float32Array(3);
  const groundPosition = new Float32Array(3);
  const originPosition = new Float32Array(3);
  let disposed = false;
  let scene;
  let pose;
  let rootOffset = 0;
  const buffers = new Set();
  const arrays = new Set();

  function buffer(target, data) {
    const handle = gl.createBuffer();
    if (!handle) throw new Error('无法分配机器人网格缓存');
    buffers.add(handle);
    gl.bindBuffer(target, handle);
    gl.bufferData(target, data, gl.STATIC_DRAW);
  }

  function upload(positions, triangles) {
    const array = gl.createVertexArray();
    if (!array) throw new Error('无法分配机器人网格');
    arrays.add(array);
    gl.bindVertexArray(array);
    buffer(gl.ARRAY_BUFFER, positions);
    gl.vertexAttribPointer(positionAttribute, 3, gl.FLOAT, false, 0, 0);
    gl.enableVertexAttribArray(positionAttribute);
    if (triangles) {
      buffer(gl.ARRAY_BUFFER, normals(positions, triangles));
      gl.vertexAttribPointer(normalAttribute, 3, gl.FLOAT, false, 0, 0);
      gl.enableVertexAttribArray(normalAttribute);
      buffer(gl.ELEMENT_ARRAY_BUFFER, triangles);
    }
    gl.bindVertexArray(null);
    return {array, count: triangles ? triangles.length : positions.length / 3};
  }

  function drawMesh(mesh, rotationValue, positionValue, gray, lit) {
    gl.bindVertexArray(mesh.array);
    gl.uniformMatrix3fv(rotationLocation, false, rotationValue);
    gl.uniform3fv(positionLocation, positionValue);
    gl.uniform1f(grayLocation, gray);
    gl.uniform1i(litLocation, +lit);
    if (lit) gl.drawElements(gl.TRIANGLES, mesh.count, gl.UNSIGNED_INT, 0);
    else gl.drawArrays(mesh.mode, 0, mesh.count);
  }

  function render() {
    if (disposed || !pose || gl.isContextLost() || !canvas.clientWidth || !canvas.clientHeight) return;
    const scale = Math.min(globalThis.devicePixelRatio || 1, 1.5, MAX_DIMENSION / Math.max(canvas.clientWidth, canvas.clientHeight));
    const width = Math.max(1, Math.round(canvas.clientWidth * scale));
    const height = Math.max(1, Math.round(canvas.clientHeight * scale));
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;
    gl.viewport(0, 0, width, height);
    gl.enable(gl.DEPTH_TEST);
    gl.clearColor(.063, .063, .063, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.useProgram(program);
    setCamera(camera, fixedTarget || pose, fixedTarget ? 0 : rootOffset, width / height);
    gl.uniformMatrix4fv(cameraLocation, false, camera);
    if (scene.groundZ !== undefined) {
      const target = fixedTarget || pose;
      const offset = fixedTarget ? 0 : rootOffset;
      browserGroundPosition(scene.groundZ, target[offset], target[offset + 1], groundPosition);
    }
    drawMesh(scene.grid, identity, groundPosition, .145, false);
    drawMesh(scene.origin, identity, originPosition, .48, false);
    for (const [index, mesh] of scene.meshes.entries()) {
      const offset = index * VALUES_PER_MESH;
      for (let axis = 0; axis < 3; axis++) position[axis] = pose[offset + axis];
      // WebGL takes column-major matrices. MuJoCo's local-to-world rotation is row-major.
      for (let col = 0; col < 3; col++) {
        for (let row = 0; row < 3; row++) rotation[col * 3 + row] = pose[offset + 3 + row * 3 + col];
      }
      drawMesh(mesh, rotation, position, mesh.gray, true);
    }
    gl.bindVertexArray(null);
  }

  function contextLost() {
    if (!disposed) onError(new Error('浏览器预览的图形上下文已中断。请重新打开预览或切换到服务器图像。'));
  }
  canvas.addEventListener('webglcontextlost', contextLost);
  const observer = globalThis.ResizeObserver ? new ResizeObserver(render) : null;
  observer?.observe(canvas);

  return {
    setScene(payload) {
      if (disposed || scene) throw new Error('浏览器预览场景已初始化');
      const meshes = decodePoseScene(payload);
      originPosition[2] = browserGroundPosition(payload.groundZ)[2];
      rootOffset = Math.max(0, meshes.findIndex(mesh => mesh.name === 'root_geom' || mesh.name === 'root')) * VALUES_PER_MESH;
      scene = {
        groundZ: payload.groundZ,
        meshes: meshes.map(mesh => ({...upload(mesh.positions, mesh.triangles), gray: mesh.gray})),
        grid: {...upload(groundGrid()), mode: gl.LINES},
        origin: {...upload(originMark), mode: gl.TRIANGLES},
      };
      if (gl.getError() !== gl.NO_ERROR) throw new Error('浏览器无法上传机器人网格。请切换到服务器图像。');
    },
    draw(payload) {
      if (!scene || (!Array.isArray(payload) && !(payload instanceof Float32Array))
          || payload.length !== scene.meshes.length * VALUES_PER_MESH
          || !payload.every(value => Number.isFinite(value) && Math.abs(value) <= 1e6)) {
        throw new Error('机器人姿态数据无效');
      }
      pose = payload;
      render();
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      pose = scene = null;
      observer?.disconnect();
      canvas.removeEventListener('webglcontextlost', contextLost);
      for (const array of arrays) gl.deleteVertexArray(array);
      for (const handle of buffers) gl.deleteBuffer(handle);
      gl.deleteProgram(program);
      arrays.clear();
      buffers.clear();
      loseContext?.loseContext();
    },
  };
}
