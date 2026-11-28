"""Read and isolate the verified original wheel-leg robot's physical assets."""

import ast
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path, PurePosixPath
import re
import stat
from tempfile import TemporaryDirectory
from threading import Lock
from xml.etree import ElementTree


TEMPLATE_ID = "original-legwheel-v1"
ENTRYPOINT = "legwheel_robot2_stl_nolinkage6_terrain.xml"
_ASSETS = {
    ENTRYPOINT: "4090a75556d69bcd5b6342c900fe5f341481a997c4da4c6eda509ccbb8af0640",
    "common/materials.xml": "83ee4f7d3f0c9b3003ad121c2c35169a32a922c437321278f27db60d577ccfac",
    "common/skybox.xml": "71db77c7c88dd4e1b54eb394deecfba673bbf539d110de68aa229dee00abf107",
    "common/visual.xml": "1e338ca511de35b902c4ca944d857c23fe4e7a5aea46a475cdc317dd454245b0",
    "martian_gray_100x100_bndblur.png": "aee7fda3308661b2b3be02ba7a85e929872627cc61adfe3c020672b21de03686",
    "meshes6/calf_left.stl": "5c494e498c9054dc97fd9af4d580891475f786829f59d4fa9896e50935a5b908",
    "meshes6/calf_right.stl": "d2ffd91c5f179705544d71c460453a5cc27cd9d1b0377673aab43cb59062dca4",
    "meshes6/root.stl": "8deef923209ad6e0b3920af192bc67ec062fd53646a8cc51235dad3f588e9f55",
    "meshes6/thigh_left.stl": "c63517ed17ef99b5c7d71c1ee6c7016a82b1c0537b427b12343a6c0f3a5855c2",
    "meshes6/thigh_right.stl": "257aa312c6e61222e931a88e5004182dc3a345c7c6f20f529fb0ac1f886d7ccf",
    "meshes6/wheel_left.stl": "29f0a4c8306411c3afd701912fb80e9bdcffdf13a0eb801616aeb12e7ee9e3c3",
    "meshes6/wheel_right.stl": "b8fec4fff967ccc6d51423d461f72f88c40a1d88881d76f9760a8a09141a0d28",
}
# The reviewed source determines field ordering, default flags, control units,
# and the relative physical asset entrypoint. Keep a revision gate until those
# details are verified for a newer installation. LF/CRLF is immaterial here.
_SOURCES = {
    "legwheel/assets.py": "55cdd05fc5ff92095706e64e4f41d376d3367499133fd42949e26f416d68300b",
    "legwheel/config.py": "e928e5b72a8be8365e50d2045f2b4bda4b577a7726f887b411788ac1e3dc18ba",
    "legwheel/env.py": "091b3211fee92849226e2f2a047012634d8f1169a2f1aac3dad065c4a9a1b643",
    "legwheel/rewards.py": "fad420a67175d570badd82b29e049a949e4977164c475d763ac5917eed81c989",
}
_AUTHOR_NETWORK_SOURCES = {
    "host/policy/rl_policy.py": "f6d894fbe5a7c5ccfd12df4c5b72305454ae10bbd526bf5016123222db4e84f3",
    "host/policy/ckpt.py": "090f9229a44999455d46bd86d091b956b2c924b89e5c59c4e7a9395df3556da3",
    "src/policy/rl_policy.cpp": "02130fb6dd2e73a3157ec478a66c0093eb629f4412e50fb72132608fe4357122",
    "src/policy/rl_policy.h": "db04b830eb65983a853826a96174faec31d0734f27250477605d4dcedaa09c84",
}
_PPO_SOURCE = "legwheel/training/ppo.py"
_PPO_SOURCE_DIGEST = "0b263dd83ca5048d9d9a30e8b62bbd20d3a59febd06aaaf76fe677ea11dea36d"
_MAX_FILES = 32
_MAX_FILE_BYTES = 8 * 1024 * 1024
_MAX_PACKAGE_BYTES = 20 * 1024 * 1024


def _field(name, label, unit):
    return {"name": name, "label": label, "unit": unit}


def _xyz(name, label, unit):
    return [_field(f"{name}_{axis}", f"{label} {axis.upper()}", unit) for axis in "xyz"]


def _pair(name, label, unit):
    return [_field(f"{name}_{side}", text + label, unit) for side, text in (("left", "左"), ("right", "右"))]


def _indexed(fields):
    return {"size": len(fields), "fields": [{"index": index, **field} for index, field in enumerate(fields)]}


def _observation_and_action():
    # Mirrors original env._get_obs with obs_history_len=1, last_act_obs=False.
    # Dimensions are indexed individually so duplicate wheel errors are visible.
    commands = [_field("command_forward", "前进速度指令", "m/s"),
                _field("command_yaw_rate", "偏航角速度指令", "rad/s"),
                _field("command_thigh_height", "高度指令（大腿角度）", "rad"),
                _field("command_roll", "侧倾角指令", "rad")]
    attitude = [_field("yaw_hold_error", "缩放正弦偏航保持误差", "1"),
                _field("pitch_balance_error", "俯仰正弦减平衡基准", "1"),
                _field("roll_command_error", "侧倾正弦减指令正弦", "1")]
    joint_position = [_field("thigh_left_position", "左大腿角", "rad"),
                      _field("wheel_left_common_position_error", "左右轮共模轮角保持误差（左槽）", "rad"),
                      _field("thigh_right_position", "右大腿角", "rad"),
                      _field("wheel_right_common_position_error", "左右轮共模轮角保持误差（右槽）", "rad")]
    joint_velocity = [
        _field(f"{joint}_{side}_velocity", f"{text}{name}角速度", "rad/s")
        for side, text in (("left", "左"), ("right", "右"))
        for joint, name in (("thigh", "大腿"), ("wheel", "轮"))
    ]
    actor_velocity = [{**row, "label": row["label"] + "（纯噪声占位）"} if row["name"].startswith("thigh")
                      else row for row in joint_velocity]
    history = [field for age in (2, 1)
               for field in _pair(f"wheel_residual_t_minus_{age}", f"轮速度残差 t−{age}", "rad/s")]
    wheel_speed = _pair("wheel_linear_velocity", "轮角速度乘轮半径", "m/s")
    error = _pair("wheel_target_velocity_error", "轮目标与实测角速度差", "rad/s")
    gyro = _xyz("gyro", "机身 IMU 局部角速度", "rad/s")
    actor = [*commands, *gyro, *attitude, *joint_position, *actor_velocity, *wheel_speed, *history, *error]
    # The appended privileged values are the clean measurement counterparts,
    # with raw thigh velocity and additional simulation-only signals.
    privileged = [*gyro, *_xyz("accelerometer", "机身 IMU 局部加速度", "m/s²"), *attitude,
                  *_xyz("up_vector", "机身局部 Z 轴在世界中的分量", "1"),
                  *joint_position, *joint_velocity, *wheel_speed,
                  _field("base_local_forward_velocity", "机身局部前进速度", "m/s"), *history, *error]
    critic = [*actor, *[{**row, "name": "clean_" + row["name"]} for row in privileged]]
    action = [
        {**field, "actuator": f"thigh_{side}_pos", "targetUnit": "rad", "scale": .25,
         "mapping": "position_delta", "targetRange": [-.5, 0.], "policyRange": [-1., 1.]}
        for side, field in zip(("left", "right"), _pair("thigh_delta", "大腿角度增量", "1"))
    ] + [
        {**field, "actuator": f"wheel_{side}_motor", "targetUnit": "rad/s", "scale": 30.,
         "mapping": "velocity_residual", "targetRange": [-30., 30.], "policyRange": [-1., 1.]}
        for side, field in zip(("left", "right"), _pair("wheel_residual", "轮角速度残差", "1"))
    ]
    return {"actor": {"key": "state", **_indexed(actor)},
            "critic": {"key": "privileged_state", **_indexed(critic)}}, _indexed(action)


_SENSOR_SPECS = {
    "accelerometer": (3, "m/s²", "site-local"), "gyro": (3, "rad/s", "site-local"),
    "framezaxis": (3, "1", "world"), "velocimeter": (3, "m/s", "site-local"),
    "framelinvel": (3, "m/s", "world"), "frameangvel": (3, "rad/s", "world"),
    "jointpos": (1, "rad", "joint"), "jointvel": (1, "rad/s", "joint"),
}


def _number_pair(node, name):
    return list(map(float, node.attrib[name].split()))


def _inspect_interface(root):
    observation, action = _observation_and_action()
    actuators = []
    for index, node in enumerate(root.findall("./actuator/*")):
        source = node.attrib
        if node.tag not in {"position", "motor"}:
            raise ValueError("Unsupported original actuator type")
        units = "rad" if node.tag == "position" else "N·m"
        row = dict(index=index, name=source["name"], kind=node.tag, joint=source["joint"], unit=units, forceUnit="N·m",
                   ctrlRange=_number_pair(node, "ctrlrange"), forceRange=_number_pair(node, "forcerange"))
        if node.tag == "motor":
            row["softwareTorqueLimitNm"] = .0295  # vel_pid.torque_limit in the verified config
        actuators.append(row)
    if [item["name"] for item in actuators] != [item["actuator"] for item in action["fields"]]:
        raise ValueError("Original policy output and MJCF actuator order disagree")

    sensors = []
    address = 0
    for index, node in enumerate(root.findall("./sensor/*")):
        if node.tag not in _SENSOR_SPECS:
            raise ValueError("Unsupported original sensor type")
        size, unit, frame = _SENSOR_SPECS[node.tag]
        source = node.attrib
        object_name = source.get("site") or source.get("joint") or source.get("objname")
        sensors.append(dict(index=index, address=address, name=source["name"], kind=node.tag,
                            object=object_name, size=size, unit=unit, frame=frame))
        address += size
    return dict(observation=observation, action=action, actuators=actuators, sensors=sensors,
                sensorValues=address, controlHz=100, physicsHz=400)


def _safe_relative(name):
    path = PurePosixPath(name)
    if not path.parts or path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
        raise ValueError("Invalid original asset path")
    return path


def _original_file(root, name):
    path = root
    relative = _safe_relative(name)
    try:
        root_info = root.lstat()
        if not stat.S_ISDIR(root_info.st_mode) or getattr(root_info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError("Original asset root must be a regular directory")
        for component in relative.parts:
            path = path / component
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                raise ValueError("Original asset paths must not contain links or reparse points")
    except OSError as exc:
        raise ValueError(f"Missing file in original asset template: {relative.as_posix()}") from exc
    if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= _MAX_FILE_BYTES:
        raise ValueError(f"Invalid original asset file size: {relative.as_posix()}")
    return path, info


def _file_key(row):
    return row.st_dev, row.st_ino, row.st_size, row.st_mtime_ns, row.st_ctime_ns


def _read_original(root, name):
    path, info = _original_file(root, name)
    with path.open("rb") as stream:
        data = stream.read(_MAX_FILE_BYTES + 1)
    if len(data) != info.st_size:
        raise ValueError(f"Original asset changed during read: {name}")
    return data


def _text_digest(data):
    return sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def _checked_source(root, name, digest):
    data = _read_original(root, name)
    if _text_digest(data) != digest:
        raise ValueError(f"Original network source is a different revision: {name}")
    return data


def _assignment(source, name):
    try:
        tree = ast.parse(source)
        values = [ast.literal_eval(node.value) for node in ast.walk(tree)
                  if isinstance(node, ast.Assign) and any(ast.unparse(target) == name for target in node.targets)]
    except (SyntaxError, TypeError, ValueError) as exc:
        raise ValueError(f"Cannot read original network setting: {name}") from exc
    if len(values) != 1:
        raise ValueError(f"Original network setting must have one static value: {name}")
    return values[0]


def _export_array(text, name, expected_size):
    matches = re.findall(rf"\bfloat\s+{name}\s*\[\]\s*=\s*{{([^}}]*)}}\s*;", text, re.S)
    if len(matches) != 1:
        raise ValueError(f"Missing or duplicate original policy array: {name}")
    numbers = re.sub(r"//[^\n]*", "", matches[0]).strip().rstrip(",")
    values = [float(token.strip()) for token in numbers.split(",")]
    if len(values) != expected_size or not all(math.isfinite(value) for value in values):
        raise ValueError(f"Unexpected original policy array size or values: {name}")
    return values


def _network_layers(sizes, key):
    layers = [{"index": 0, "kind": "input", "size": sizes[0], "activation": None, "key": key}]
    last = len(sizes) - 1
    for index, size in enumerate(sizes[1:], 1):
        layers.append(dict(index=index, kind="dense", size=size, activation="linear" if index == last else "silu"))
    edges = [{"from": index, "to": index + 1, "kind": "dense", "parameters": (inputs + 1) * outputs}
             for index, (inputs, outputs) in enumerate(zip(sizes, sizes[1:]))]
    return dict(layers=layers, edges=edges)


def _describe_network(deploy, original, smoke):
    sources = {name: _checked_source(deploy, name, digest) for name, digest in _AUTHOR_NETWORK_SOURCES.items()}
    host = sources["host/policy/rl_policy.py"]
    sizes, action_size = _assignment(host, "LAYER_SIZES"), _assignment(host, "ACTION_SIZE")
    observation, action = _observation_and_action()
    if sizes != (observation["actor"]["size"], 64, 64, 8) or type(action_size) is not int or action_size != action["size"]:
        raise ValueError("Original policy architecture differs from the verified observation and action interface")
    cpp = sources["src/policy/rl_policy.cpp"]
    export = cpp.decode("utf-8")
    checkpoint = _assignment(sources["host/policy/ckpt.py"], "DEPLOY_CKPT")
    if (f"// Extracted from checkpoint: {checkpoint}" not in export
            or f'#define DEPLOY_CKPT "{checkpoint}"' not in sources["src/policy/rl_policy.h"].decode("utf-8")):
        raise ValueError("Original policy checkpoint identities disagree")
    average = _export_array(export, "state_mean", sizes[0])
    deviation = _export_array(export, "state_std", sizes[0])
    if any(value <= 0 for value in deviation):
        raise ValueError("Original observation standard deviations must be positive")
    _export_array(export, "weights", sum(inputs * outputs for inputs, outputs in zip(sizes, sizes[1:])))
    _export_array(export, "biases", sum(sizes[1:]))

    # The verified original get_ppo_config enables running-stat normalization,
    # and train_ppo calls Brax's PPO factory with the short runner's overrides.
    _checked_source(original, _PPO_SOURCE, _PPO_SOURCE_DIGEST)
    short_config = _read_original(smoke.parent, smoke.name)
    if (_assignment(short_config, "params_cfg.network_factory.policy_hidden_layer_sizes") != [64, 64]
            or _assignment(short_config, "params_cfg.network_factory.value_hidden_layer_sizes") != [512] * 4):
        raise ValueError("The short training network evidence differs from the verified configuration")

    # Brax NormalTanhDistribution splits the eight raw outputs into location and
    # scale. Deployment applies tanh and keeps only the four location channels.
    actor = dict(source="author-export", checkpoint=checkpoint, sha256=sha256(cpp).hexdigest(),
                 **_network_layers(sizes, observation["actor"]["key"]),
                 normalization=dict(kind="standardization", formula="(x − mean) / std", mean=average, std=deviation),
                 trainingDistribution=dict(kind="tanh-normal", scaleFormula="softplus(raw_scale) + 0.001"),
                 outputGroups=[dict(id="location", label="动作分布位置参数", start=0, count=action_size,
                                    activation="tanh", usedByDeployment=True),
                               dict(id="scale", label="训练分布尺度参数", start=action_size, count=action_size,
                                    activation="softplus", usedByDeployment=False)])
    critic = dict(source="short-training-config", **_network_layers((observation["critic"]["size"], 512, 512, 512, 512, 1),
                                                                    observation["critic"]["key"]),
                  normalization=dict(kind="running-standardization"),
                  outputGroups=[dict(id="value", label="状态价值 V(s)", start=0, count=1, activation="linear")])
    return dict(schemaVersion=1, actor=actor, critic=critic)


def _read_bundle(root):
    contents = {}
    to_visit = [ENTRYPOINT]
    total = 0
    entry = None
    while to_visit:
        relative = to_visit.pop()
        if relative in contents:
            continue
        expected = _ASSETS.get(relative)
        if expected is None:
            raise ValueError("Unrecognized original asset dependency")
        payload = _read_original(root, relative)
        xml = relative.endswith(".xml")
        digest = _text_digest(payload) if xml else sha256(payload).hexdigest()
        if digest != expected:
            raise ValueError(f"Original robot asset differs from the verified template: {relative}")
        contents[relative] = payload
        total += len(payload)
        if total > _MAX_PACKAGE_BYTES or len(contents) > _MAX_FILES:
            raise ValueError("Original asset package exceeds the supported size")
        if not xml:
            continue
        if b"<!DOCTYPE" in payload.upper():
            raise ValueError("External XML definitions are unsupported")
        try:
            tree = ElementTree.fromstring(payload)
        except ElementTree.ParseError as exc:
            raise ValueError(f"Invalid original robot XML: {relative}") from exc
        if relative == ENTRYPOINT:
            entry = tree
        for node in tree.iter():
            if node.tag == "compiler" and {"assetdir", "meshdir", "texturedir", "strippath"} & node.attrib.keys():
                raise ValueError("Unsupported original asset directory remapping")
            if "file" in node.attrib:
                dependency = _safe_relative(node.attrib["file"])
                if dependency.suffix not in {".xml", ".stl", ".png"}:
                    raise ValueError("Unsupported original asset dependency type")
                to_visit.append((PurePosixPath(relative).parent / dependency).as_posix())
    if contents.keys() != _ASSETS.keys():
        raise ValueError("Incomplete original robot asset dependency graph")
    return contents, entry


def _file_rows(contents):
    return [dict(path=name, bytes=len(payload), sha256=sha256(payload).hexdigest())
            for name, payload in sorted(contents.items())]


def _asset_digest(files):
    encoded = json.dumps(files, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return sha256(encoded).hexdigest()


def _verify_selected(files, expected):
    if not isinstance(files, list) or len(files) != len(expected):
        raise ValueError("Select the complete original robot asset directory")
    selected = {}
    for row in files:
        if not isinstance(row, dict) or set(row) != {"path", "bytes", "sha256"}:
            raise ValueError("Invalid original asset selection manifest")
        name, count, digest = row["path"], row["bytes"], row["sha256"]
        if (not isinstance(name, str) or name in selected or type(count) is not int
                or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)):
            raise ValueError("Invalid original asset selection manifest")
        selected[name] = row
    if selected != {row["path"]: row for row in expected}:
        raise ValueError("Selected files do not match the installed original robot template")


def verify_materialized(directory, manifest):
    """Resolve only an exactly verified copied robot model inside this attempt."""
    if (not isinstance(manifest, dict) or manifest.get("schemaVersion") != 1 or manifest.get("templateId") != TEMPLATE_ID
            or manifest.get("entrypoint") != ENTRYPOINT):
        raise ValueError("Invalid original robot asset manifest")
    root = Path(directory) / "assets"
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Missing isolated original robot assets")
    contents, _ = _read_bundle(root)
    files = _file_rows(contents)
    _verify_selected(manifest.get("files"), files)
    if manifest.get("assetDigest") != _asset_digest(files):
        raise ValueError("Isolated original robot asset identity mismatch")
    return (root / ENTRYPOINT).resolve(strict=True)


class LegwheelAssets:
    def __init__(self, original_root):
        original_root = Path(original_root or Path.home() / "projects/tenny-reference")
        self.source = (original_root / "mujoco_legwheel_rl_public").resolve()
        self.root = self.source / "assets"
        self._cache = None
        self._network_cache = None
        self._lock = Lock()

    def _stat_key(self, files):
        return tuple(_file_key(row)
                     for root, names in ((self.root, files), (self.source, _SOURCES))
                     for _, row in (_original_file(root, name) for name in names))

    def _snapshot(self):
        sources = []
        for name, digest in _SOURCES.items():
            data = _read_original(self.source, name)
            if _text_digest(data) != digest:
                raise ValueError(f"Original interface source is a different revision: {name}")
            sources.append(dict(path=name, bytes=len(data), sha256=sha256(data).hexdigest()))
        contents, entry = _read_bundle(self.root)
        files = _file_rows(contents)
        manifest = dict(schemaVersion=1, templateId=TEMPLATE_ID, entrypoint=ENTRYPOINT,
                        assetDigest=_asset_digest(files), files=files, interfaceSources=sources,
                        interface=_inspect_interface(entry))
        return contents, manifest

    def describe(self):
        with self._lock:
            key = self._stat_key(_ASSETS)
            if self._cache is not None:
                old_key, manifest = self._cache
                if key == old_key:
                    return deepcopy(manifest)
            _, manifest = self._snapshot()
            if key == self._stat_key(_ASSETS):
                self._cache = key, manifest
            return deepcopy(manifest)

    def verify_selection(self, files):
        _, manifest = self._snapshot()
        _verify_selected(files, manifest["files"])
        return manifest

    def describe_network(self, training_smoke):
        deploy = self.source.parent / "mujoco_esp32_robot_deploy_public"
        smoke = Path(training_smoke)
        inputs = [(deploy, name) for name in _AUTHOR_NETWORK_SOURCES] + [(self.source, _PPO_SOURCE), (smoke.parent, smoke.name)]
        with self._lock:
            key = tuple(_file_key(_original_file(root, name)[1]) for root, name in inputs)
            if self._network_cache is not None and key == self._network_cache[0]:
                return deepcopy(self._network_cache[1])
            network = _describe_network(deploy, self.source, smoke)
            after = tuple(_file_key(_original_file(root, name)[1]) for root, name in inputs)
            if key == after:
                self._network_cache = key, network
            return deepcopy(network)

    def materialize(self, directory, files=None):
        directory = Path(directory)
        contents, manifest = self._snapshot()
        if files is not None:
            _verify_selected(files, manifest["files"])
        target = directory / "assets"
        if target.exists() or target.is_symlink():
            raise ValueError("Original robot assets are already isolated in this attempt")
        with TemporaryDirectory(prefix=".assets-", dir=directory) as tmp:
            isolated = Path(tmp) / "assets"
            for name, payload in contents.items():
                output = isolated / name
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(payload)
            verify_materialized(tmp, manifest)
            _, current = self._snapshot()
            if current != manifest:
                raise ValueError("Original robot asset template changed while preparing the attempt")
            isolated.rename(target)
        return manifest
